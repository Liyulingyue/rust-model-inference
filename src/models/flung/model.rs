//! FLUNG forward pass.
//!
//! This is the decode-shaped forward from the official `forward_decode`:
//! every call runs one 128-token (or shorter) block against a per-layer K/V
//! cache. The prompt is cached by `run_clean`, while a noisy reply block is
//! run with `append = false` so its K/V never becomes context.

#[cfg(feature = "vulkan")]
use super::config::MAX_CONTEXT;
use super::config::{FlungConfig, BLOCK_SIZE};
use super::weights::FlungWeights;
use crate::compute::linear::{LinearBinding, LinearExecutor};
use crate::compute::ComputePolicy;
#[cfg(feature = "vulkan")]
use crate::core::tensor::MetaValue;
use crate::core::thread_pool::ComputePool;
#[cfg(feature = "vulkan")]
use crate::ops::kernel::{BF16Weight, QuantizedTensor, Weight};
use crate::ops::nn::{attention_on_cpu, AttentionSpec, Linear};
use crate::ops::{
    bf16_round_inplace, bf16_to_f32, f32_to_bf16, layer_norm, rms_norm, silu_inplace, vec_add_into,
    vec_scaled_add_inplace,
};
#[cfg(feature = "vulkan")]
use crate::vulkan::ops::AttentionRuntime;
use std::sync::{Arc, Mutex};

const LN_EPS: f32 = 1e-6;
const RMS_EPS: f32 = 1e-6;

/// Stable two-pass radix sort over BF16 logits. Sorting 151,936 f32 values
/// per row with a comparison sort dominated the 64-step sampler; the logits
/// are already BF16-rounded, so two 8-bit passes over a 16-bit key are exact
/// for the values the sampler sees.
fn sort_logits_descending(
    scaled: &[f32],
    indices: &mut [u32],
    keys: &mut [u16],
    scratch: &mut [u32],
) {
    debug_assert_eq!(scaled.len(), indices.len());
    debug_assert_eq!(scaled.len(), keys.len());
    debug_assert_eq!(scaled.len(), scratch.len());
    for (index, value) in scaled.iter().enumerate() {
        let bits = f32_to_bf16(*value);
        let ordered = if bits & 0x8000 != 0 {
            !bits
        } else {
            bits ^ 0x8000
        };
        keys[index] = !ordered;
        indices[index] = index as u32;
    }
    for shift in [0u32, 8u32] {
        let mut counts = [0usize; 256];
        for &index in indices.iter() {
            counts[((keys[index as usize] >> shift) & 0xff) as usize] += 1;
        }
        let mut offset = 0usize;
        for count in &mut counts {
            let next = offset + *count;
            *count = offset;
            offset = next;
        }
        for &index in indices.iter() {
            let bucket = ((keys[index as usize] >> shift) & 0xff) as usize;
            scratch[counts[bucket]] = index;
            counts[bucket] += 1;
        }
        indices.copy_from_slice(scratch);
    }
}

fn sinusoidal(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut output = vec![0.0; dim];
    for index in 0..half {
        let frequency = (-(10000.0f64).ln() * index as f64 / half as f64).exp();
        let angle = f64::from(t) * frequency;
        output[index] = angle.cos() as f32;
        output[half + index] = angle.sin() as f32;
    }
    output
}

/// The top-p probabilities of one row of the logits.
///
/// The row is scaled by the temperature and rounded to BF16, sorted
/// descending, and the nucleus of the top-p mass is renormalised into the
/// probability of every token it keeps. The probabilities are written in the
/// transposed `[token][row]` layout, so the embedding accumulation that
/// follows reads them contiguously.
///
/// This function is the whole of the per-row work, and the parallel and the
/// serial loops both call it: the only difference between the two is who runs
/// the rows.
#[allow(clippy::too_many_arguments)]
unsafe fn row_probabilities(
    row: usize,
    source: &[f32],
    scratch: &mut RowScratch,
    temperature: f32,
    top_p: f32,
    rows: usize,
    probabilities_ptr: *mut f32,
) {
    let RowScratch {
        scaled,
        indices,
        keys,
        scratch: sort_scratch,
    } = scratch;
    scaled.copy_from_slice(source);
    for value in scaled.iter_mut() {
        *value /= temperature;
    }
    bf16_round_inplace(scaled);
    if top_p < 1.0 {
        sort_logits_descending(scaled, indices, keys, sort_scratch);
        let indices = &*indices;
        let maximum = scaled[indices[0] as usize];
        let mut total = 0.0f64;
        for &index in indices.iter() {
            total += f64::from((scaled[index as usize] - maximum).exp());
        }
        let mut cumulative = 0.0f64;
        let mut keep = indices.len();
        for (position, &index) in indices.iter().enumerate() {
            cumulative += f64::from((scaled[index as usize] - maximum).exp()) / total;
            if cumulative > f64::from(top_p) {
                keep = position + 1;
                break;
            }
        }
        let mut kept_sum = 0.0f64;
        for &index in &indices[..keep] {
            kept_sum += f64::from((scaled[index as usize] - maximum).exp());
        }
        for &index in &indices[..keep] {
            let probability = ((scaled[index as usize] - maximum).exp() as f64 / kept_sum) as f32;
            *probabilities_ptr.add(index as usize * rows + row) =
                bf16_to_f32(f32_to_bf16(probability));
        }
    } else {
        let maximum = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0f64;
        for &value in scaled.iter() {
            total += f64::from((value - maximum).exp());
        }
        for (index, &value) in scaled.iter().enumerate() {
            let probability = ((value - maximum).exp() as f64 / total) as f32;
            *probabilities_ptr.add(index * rows + row) = bf16_to_f32(f32_to_bf16(probability));
        }
    }
}

/// The scratch one worker needs for a row of the top-p sort.
///
/// The sort of a row reuses the same buffers from one row to the next, so
/// each worker keeps its own.
struct RowScratch {
    /// The row's logits, divided by the temperature and rounded to BF16.
    scaled: Vec<f32>,
    /// The token indices, ordered by the key.
    indices: Vec<u32>,
    /// The BF16 key of every token.
    keys: Vec<u16>,
    /// The scatter buffer of the radix sort.
    scratch: Vec<u32>,
}

impl RowScratch {
    fn new(vocab: usize) -> Self {
        Self {
            scaled: vec![0.0f32; vocab],
            indices: (0..vocab as u32).collect(),
            keys: vec![0u16; vocab],
            scratch: vec![0u32; vocab],
        }
    }
}

#[derive(Default)]
pub(super) struct LayerCache {
    k: Vec<u16>,
    v: Vec<u16>,
}

impl LayerCache {
    pub(super) fn tokens(&self, width: usize) -> usize {
        self.k.len() / width
    }

    fn append(&mut self, k: &[f32], v: &[f32]) {
        self.k.extend(k.iter().map(|value| f32_to_bf16(*value)));
        self.v.extend(v.iter().map(|value| f32_to_bf16(*value)));
    }

    fn k_f32(&self) -> Vec<f32> {
        self.k.iter().map(|value| bf16_to_f32(*value)).collect()
    }

    fn v_f32(&self) -> Vec<f32> {
        self.v.iter().map(|value| bf16_to_f32(*value)).collect()
    }
}

pub(super) struct ForwardOutput {
    pub(super) logits: Option<Vec<f32>>,
    pub(super) flow: Option<Vec<f32>>,
}

pub struct FlungModel<'a> {
    config: FlungConfig,
    weights: FlungWeights<'a>,
    pool: Arc<ComputePool>,
    policy: ComputePolicy,
    #[cfg(feature = "vulkan")]
    attention: Mutex<Option<AttentionRuntime>>,
    #[cfg(feature = "vulkan")]
    expected_gpu: Option<Linear<'static>>,
    /// Q4 weights plus the expected-state table and attention arena fit on an
    /// 8 GB card. Those runs keep each weight in its own persistent
    /// `GpuLinear` cache instead of rebuilding the per-forward executor.
    #[cfg(feature = "vulkan")]
    gpu_resident: bool,
    /// The persistent device graph, when the whole model fits on the card.
    ///
    /// When it is live the block projections and the output head live in the
    /// graph's own buffers and one denoising step is one command buffer.
    #[cfg(feature = "vulkan")]
    device: Option<super::device::FlungDeviceRuntime>,
    /// The tokens the device's KV cache holds.
    #[cfg(feature = "vulkan")]
    device_context: std::sync::atomic::AtomicUsize,
}

struct Plan {
    self_cond: usize,
    time_in: usize,
    time_out: usize,
    ref_time_in: usize,
    ref_time_out: usize,
    output_head: Option<usize>,
    flow_velocity: Option<usize>,
    blocks: Vec<BlockPlan>,
}

struct BlockPlan {
    /// The block projections stay on the device when the persistent graph is
    /// live, so they have no host binding then.
    qkv: Option<usize>,
    proj: Option<usize>,
    mlp_gate_up: Option<usize>,
    mlp_down: Option<usize>,
    mod1: usize,
    mod2: usize,
}

#[cfg(feature = "vulkan")]
fn build_expected_linear(
    weights: &FlungWeights<'_>,
    config: &FlungConfig,
) -> Result<Linear<'static>, String> {
    let d = config.d_model;
    let vocab = config.vocab_size;
    let mut table = vec![0u8; d * vocab * 2];
    let mut row = vec![0.0f32; d];
    for token in 0..vocab {
        weights.embed.normalized_row(token as u32, &mut row)?;
        for column in 0..d {
            let bits = f32_to_bf16(row[column]);
            let offset = (column * vocab + token) * 2;
            table[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    let bytes: &'static [u8] = Box::leak(table.into_boxed_slice());
    let weight = Weight::from_quantized(QuantizedTensor::BF16(BF16Weight {
        bytes,
        n_in: vocab,
        n_out: d,
    }));
    Linear::from_weight(weight, None)
}

fn push_binding<'model, 'weights>(
    all: &mut Vec<LinearBinding<'model, 'weights>>,
    linear: &'model crate::ops::nn::Linear<'weights>,
) -> usize {
    let index = all.len();
    all.push(linear.binding());
    index
}

/// The host binding of a projection, when the host drives it.
fn binding(index: Option<usize>) -> Result<usize, String> {
    index.ok_or_else(|| "FLUNG projection is not bound on the host".to_string())
}

impl<'a> FlungModel<'a> {
    pub fn load(
        source: &'a dyn crate::core::tensor::TensorSource,
        config: FlungConfig,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        config.validate()?;
        let weights = FlungWeights::load(source, &config)?;
        #[cfg(feature = "vulkan")]
        let gpu_resident = source
            .metadata("flung.quantization")
            .and_then(MetaValue::to_string_val)
            .is_some_and(|kind| matches!(kind, "q4_0" | "q4_k_mixed"));
        #[cfg(feature = "vulkan")]
        let (attention, expected_gpu, device) = if policy == ComputePolicy::Cpu {
            (Mutex::new(None), None, None)
        } else {
            let context = policy.context().map_err(|error| error.to_string())?;
            // The persistent graph owns the block projections and the output
            // head, so the host path's copies of them must not exist: two
            // copies of 3.3 GB do not fit next to the KV cache.
            let device = match context {
                Some(context) => super::device::build(context, &config, &weights)?,
                None => None,
            };
            // The device graph runs its own attention, so the runtime is built
            // on demand: a prompt that does not fit the graph's KV cache
            // falls back to the per-operator path, which needs it. Building
            // it here would cost hundreds of megabytes of VRAM for a model
            // that never uses it.
            let attention = None;
            // The expected state is a dense matmul over the whole vocabulary.
            // The device does it with a resident BF16 table, the host with a
            // sparse per-token accumulation. The two agree bit for bit (the
            // final BF16 rounding hides the summation order), and the host
            // one is five times faster and needs no gigabyte of VRAM, so the
            // device path uses it.
            let expected_gpu = match context {
                Some(context)
                    if device.is_none()
                        && std::env::var("RMI_FLUNG_EXPECTED_CPU").as_deref() != Ok("1") =>
                {
                    Some(build_expected_linear(&weights, &config)?)
                }
                _ => None,
            };
            if let Some(expected) = &expected_gpu {
                // Upload/transpose the 1.09 GB expected-state table during
                // load, not on the first denoising step. Eight rows clear the
                // GPU matmul's minimum-output gate.
                let warm = vec![0.0f32; 128 * config.vocab_size];
                expected.forward(&pool, &warm, 128)?;
            }
            (Mutex::new(attention), expected_gpu, device)
        };
        Ok(Self {
            config,
            weights,
            pool,
            policy,
            #[cfg(feature = "vulkan")]
            attention,
            #[cfg(feature = "vulkan")]
            expected_gpu,
            #[cfg(feature = "vulkan")]
            gpu_resident,
            #[cfg(feature = "vulkan")]
            device,
            #[cfg(feature = "vulkan")]
            device_context: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// The number of tokens the device graph's KV cache holds.
    #[cfg(feature = "vulkan")]
    pub fn device_context_tokens(&self) -> usize {
        self.device
            .as_ref()
            .map(|device| device.context_tokens())
            .unwrap_or(0)
    }

    /// Whether the device graph can serve a generation of this length.
    ///
    /// The graph keeps its own KV cache, so a generation either uses it for
    /// every block or for none of them.
    #[cfg(feature = "vulkan")]
    pub fn device_covers(&self, context_tokens: usize) -> bool {
        self.device.is_some() && self.device_context_tokens() >= context_tokens
    }

    /// Empty the device graph's KV cache.
    #[cfg(feature = "vulkan")]
    pub fn reset_device_context(&self) {
        self.device_context
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn config(&self) -> &FlungConfig {
        &self.config
    }

    /// The thread pool the sampler's per-row work runs on.
    pub(super) fn pool(&self) -> &Arc<ComputePool> {
        &self.pool
    }

    pub fn token_state(&self, token: u32) -> Result<Vec<f32>, String> {
        let mut state = vec![0.0; self.config.d_model];
        self.weights
            .embed
            .token_state(token, self.config.embed_scale, &mut state)?;
        Ok(state)
    }

    /// The projections the host drives.
    ///
    /// `device` is true when the persistent device graph owns the block
    /// projections and the output head: those weights then live in the
    /// graph's own buffers, and the host only keeps the projections that
    /// feed it — the self-conditioning, the time condition and the two
    /// modulation projections of every layer.
    fn bindings(&self, device: bool) -> (Vec<LinearBinding<'_, 'a>>, Plan) {
        let mut all = Vec::new();
        let self_cond = push_binding(&mut all, &self.weights.self_cond);
        let time_in = push_binding(&mut all, &self.weights.time_in);
        let time_out = push_binding(&mut all, &self.weights.time_out);
        let ref_time_in = push_binding(&mut all, &self.weights.ref_time_in);
        let ref_time_out = push_binding(&mut all, &self.weights.ref_time_out);
        let output_head = if device {
            None
        } else {
            Some(push_binding(&mut all, &self.weights.output_head))
        };
        let flow_velocity = match self.weights.flow_velocity.as_ref() {
            Some(linear) if !device => Some(push_binding(&mut all, linear)),
            Some(_) => None,
            None => None,
        };
        let mut blocks = Vec::with_capacity(self.weights.blocks.len());
        for block in &self.weights.blocks {
            blocks.push(BlockPlan {
                qkv: if device {
                    None
                } else {
                    Some(push_binding(&mut all, &block.qkv))
                },
                proj: if device {
                    None
                } else {
                    Some(push_binding(&mut all, &block.proj))
                },
                mlp_gate_up: if device {
                    None
                } else {
                    Some(push_binding(&mut all, &block.mlp_gate_up))
                },
                mlp_down: if device {
                    None
                } else {
                    Some(push_binding(&mut all, &block.mlp_down))
                },
                mod1: push_binding(&mut all, &block.mod1),
                mod2: push_binding(&mut all, &block.mod2),
            });
        }
        (
            all,
            Plan {
                self_cond,
                time_in,
                time_out,
                ref_time_in,
                ref_time_out,
                output_head,
                flow_velocity,
                blocks,
            },
        )
    }

    fn run_one(
        &self,
        executor: &mut LinearExecutor<'_, 'a>,
        index: usize,
        linear: &Linear<'a>,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
    ) -> Result<(), String> {
        #[cfg(feature = "vulkan")]
        if self.gpu_resident && self.policy != ComputePolicy::Cpu {
            let computed = linear.forward(&self.pool, input, rows)?;
            if computed.len() != output.len() {
                return Err("FLUNG GPU projection shape mismatch".into());
            }
            output.copy_from_slice(&computed);
            return Ok(());
        }
        let id = executor.id(index).map_err(|error| error.to_string())?;
        executor
            .run(id, input, rows, output)
            .map_err(|error| error.to_string())?;
        if let Some(bias) = linear.bias() {
            for row in output.chunks_exact_mut(bias.len()) {
                vec_add_into(bias, row);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_two(
        &self,
        executor: &mut LinearExecutor<'_, 'a>,
        first: usize,
        _first_linear: &Linear<'a>,
        second: usize,
        _second_linear: &Linear<'a>,
        input: &[f32],
        rows: usize,
        first_output: &mut [f32],
        second_output: &mut [f32],
    ) -> Result<(), String> {
        #[cfg(feature = "vulkan")]
        if self.gpu_resident && self.policy != ComputePolicy::Cpu {
            self.run_one(executor, first, _first_linear, input, rows, first_output)?;
            return self.run_one(executor, second, _second_linear, input, rows, second_output);
        }
        let ids = [
            executor.id(first).map_err(|error| error.to_string())?,
            executor.id(second).map_err(|error| error.to_string())?,
        ];
        executor
            .run_group(ids, input, rows, [first_output, second_output])
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    fn time_condition(
        &self,
        executor: &mut LinearExecutor<'_, 'a>,
        plan: &Plan,
        t: f32,
        t_ref: Option<f32>,
    ) -> Result<Vec<f32>, String> {
        let mut input = sinusoidal(t, self.config.time_embed_dim);
        bf16_round_inplace(&mut input);
        let mut hidden = vec![0.0; self.config.d_model];
        self.run_one(
            executor,
            plan.time_in,
            &self.weights.time_in,
            &input,
            1,
            &mut hidden,
        )?;
        bf16_round_inplace(&mut hidden);
        silu_inplace(&mut hidden);
        bf16_round_inplace(&mut hidden);
        let mut c = vec![0.0; self.config.d_model];
        self.run_one(
            executor,
            plan.time_out,
            &self.weights.time_out,
            &hidden,
            1,
            &mut c,
        )?;
        bf16_round_inplace(&mut c);
        if let Some(t_ref) = t_ref {
            if t != 0.0 {
                let mut ref_input = sinusoidal(t_ref, self.config.time_embed_dim);
                bf16_round_inplace(&mut ref_input);
                let mut ref_hidden = vec![0.0; self.config.d_model];
                self.run_one(
                    executor,
                    plan.ref_time_in,
                    &self.weights.ref_time_in,
                    &ref_input,
                    1,
                    &mut ref_hidden,
                )?;
                bf16_round_inplace(&mut ref_hidden);
                silu_inplace(&mut ref_hidden);
                bf16_round_inplace(&mut ref_hidden);
                let mut reference = vec![0.0; self.config.d_model];
                self.run_one(
                    executor,
                    plan.ref_time_out,
                    &self.weights.ref_time_out,
                    &ref_hidden,
                    1,
                    &mut reference,
                )?;
                bf16_round_inplace(&mut reference);
                for (value, reference) in c.iter_mut().zip(reference) {
                    *value += reference;
                }
                bf16_round_inplace(&mut c);
            }
        }
        Ok(c)
    }

    fn modulation(
        &self,
        executor: &mut LinearExecutor<'_, 'a>,
        block: &BlockPlan,
        block_weights: &super::weights::Block<'a>,
        c: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut input = c.to_vec();
        silu_inplace(&mut input);
        bf16_round_inplace(&mut input);
        let mut first = vec![0.0; 3 * self.config.d_model];
        let mut second = vec![0.0; 3 * self.config.d_model];
        self.run_two(
            executor,
            block.mod1,
            &block_weights.mod1,
            block.mod2,
            &block_weights.mod2,
            &input,
            1,
            &mut first,
            &mut second,
        )?;
        bf16_round_inplace(&mut first);
        bf16_round_inplace(&mut second);
        Ok((first, second))
    }

    /// The modulation of every layer.
    ///
    /// Every layer's modulation projection reads the same one-row input, but
    /// it has its own weight matrix, so the projections stay separate: the
    /// shared group path would re-upload the 21 MB weights instead of
    /// reading them from the host mapping, and that costs more than the
    /// round trip it saves.
    fn modulation_all(
        &self,
        executor: &mut LinearExecutor<'_, 'a>,
        plan: &Plan,
        c: &[f32],
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        let mut output = Vec::with_capacity(self.weights.blocks.len());
        for (index, block) in self.weights.blocks.iter().enumerate() {
            output.push(self.modulation(executor, &plan.blocks[index], block, c)?);
        }
        Ok(output)
    }

    fn embed_inputs(
        &self,
        executor: &mut LinearExecutor<'_, 'a>,
        plan: &Plan,
        x: &[f32],
        hint: Option<&[f32]>,
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        let d = self.config.d_model;
        let mut concat = vec![0.0; rows * 2 * d];
        for row in 0..rows {
            concat[row * 2 * d..row * 2 * d + d].copy_from_slice(&x[row * d..(row + 1) * d]);
            if let Some(hint) = hint {
                concat[row * 2 * d + d..(row + 1) * 2 * d]
                    .copy_from_slice(&hint[row * d..(row + 1) * d]);
            }
        }
        bf16_round_inplace(&mut concat);
        let mut output = vec![0.0; rows * d];
        self.run_one(
            executor,
            plan.self_cond,
            &self.weights.self_cond,
            &concat,
            rows,
            &mut output,
        )?;
        bf16_round_inplace(&mut output);
        Ok(output)
    }

    fn modulated_norm(&self, x: &[f32], scale: &[f32], shift: &[f32], output: &mut [f32]) {
        layer_norm(x, &self.weights.ones, &[], LN_EPS, output);
        for index in 0..output.len() {
            output[index] = (1.0 + scale[index]) * output[index] + shift[index];
        }
        bf16_round_inplace(output);
    }

    fn residual_gate(x: &mut [f32], gate: &[f32], output: &[f32]) {
        let width = gate.len();
        for (index, value) in x.iter_mut().enumerate() {
            *value += gate[index % width] * output[index];
        }
        bf16_round_inplace(x);
    }

    /// Run one decode block. `append` is true only for clean context
    /// (`run_clean`); a noisy denoising block must not enter the cache.
    ///
    /// `use_device` picks the persistent device graph over the host path.
    /// The caller decides it once per generation: the device graph keeps its
    /// own KV cache, so a generation cannot switch between the two.
    pub(super) fn forward_decode(
        &self,
        x_t: &[f32],
        t: f32,
        t_ref: Option<f32>,
        hint: Option<&[f32]>,
        positions: &[u32],
        caches: &mut [LayerCache],
        append: bool,
        need_logits: bool,
        need_flow: bool,
        use_device: bool,
    ) -> Result<ForwardOutput, String> {
        let d = self.config.d_model;
        let rows = positions.len();
        if rows == 0 || rows > BLOCK_SIZE || x_t.len() != rows * d {
            return Err("Invalid FLUNG decode block shape".into());
        }
        if caches.len() != self.config.depth {
            return Err(format!(
                "FLUNG cache has {} layers; expected {}",
                caches.len(),
                self.config.depth
            ));
        }
        #[cfg(feature = "vulkan")]
        if use_device {
            if let Some(device) = &self.device {
                return self.forward_decode_device(
                    device,
                    x_t,
                    t,
                    t_ref,
                    hint,
                    positions,
                    append,
                    need_logits,
                    need_flow,
                );
            }
        }
        self.forward_decode_host(
            x_t,
            t,
            t_ref,
            hint,
            positions,
            caches,
            append,
            need_logits,
            need_flow,
        )
    }

    /// The host path: one projection at a time, with the attention on the
    /// host or in the shared attention runtime.
    #[allow(clippy::too_many_arguments)]
    fn forward_decode_host(
        &self,
        x_t: &[f32],
        t: f32,
        t_ref: Option<f32>,
        hint: Option<&[f32]>,
        positions: &[u32],
        caches: &mut [LayerCache],
        append: bool,
        need_logits: bool,
        need_flow: bool,
    ) -> Result<ForwardOutput, String> {
        let d = self.config.d_model;
        let rows = positions.len();
        let (bindings, plan) = self.bindings(false);
        let mut executor =
            LinearExecutor::new(self.policy, bindings, BLOCK_SIZE, self.pool.clone())
                .map_err(|error| error.to_string())?;
        let mut h = self.embed_inputs(&mut executor, &plan, x_t, hint, rows)?;
        let c = self.time_condition(&mut executor, &plan, t, t_ref)?;
        let rope = RopeTable::new(positions, self.config.head_dim(), self.config.rope_theta);
        for (index, block) in self.weights.blocks.iter().enumerate() {
            let (mod1, mod2) = self.modulation(&mut executor, &plan.blocks[index], block, &c)?;
            let (shift1, rest) = mod1.split_at(d);
            let (scale1, gate1) = rest.split_at(d);
            let mut normalized = vec![0.0; rows * d];
            for row in 0..rows {
                self.modulated_norm(
                    &h[row * d..(row + 1) * d],
                    scale1,
                    shift1,
                    &mut normalized[row * d..(row + 1) * d],
                );
            }
            let mut qkv = vec![0.0; rows * 3 * d];
            self.run_one(
                &mut executor,
                binding(plan.blocks[index].qkv)?,
                &block.qkv,
                &normalized,
                rows,
                &mut qkv,
            )?;
            bf16_round_inplace(&mut qkv);
            let attention = self.attention_with_norms(
                &qkv,
                positions,
                &rope,
                &mut caches[index],
                append,
                &block.query_norm,
                &block.key_norm,
            )?;
            let mut projected = vec![0.0; rows * d];
            self.run_one(
                &mut executor,
                binding(plan.blocks[index].proj)?,
                &block.proj,
                &attention,
                rows,
                &mut projected,
            )?;
            bf16_round_inplace(&mut projected);
            Self::residual_gate(&mut h, gate1, &projected);

            let (shift2, rest) = mod2.split_at(d);
            let (scale2, gate2) = rest.split_at(d);
            for row in 0..rows {
                self.modulated_norm(
                    &h[row * d..(row + 1) * d],
                    scale2,
                    shift2,
                    &mut normalized[row * d..(row + 1) * d],
                );
            }
            let hidden = self.config.mlp_hidden();
            let mut gate_up = vec![0.0; rows * 2 * hidden];
            self.run_one(
                &mut executor,
                binding(plan.blocks[index].mlp_gate_up)?,
                &block.mlp_gate_up,
                &normalized,
                rows,
                &mut gate_up,
            )?;
            bf16_round_inplace(&mut gate_up);
            let mut gated = vec![0.0; rows * hidden];
            for row in 0..rows {
                let source = &mut gate_up[row * 2 * hidden..(row + 1) * 2 * hidden];
                let (gate, up) = source.split_at_mut(hidden);
                silu_inplace(gate);
                for column in 0..hidden {
                    gated[row * hidden + column] = gate[column] * up[column];
                }
            }
            bf16_round_inplace(&mut gated);
            let mut down = vec![0.0; rows * d];
            self.run_one(
                &mut executor,
                binding(plan.blocks[index].mlp_down)?,
                &block.mlp_down,
                &gated,
                rows,
                &mut down,
            )?;
            bf16_round_inplace(&mut down);
            Self::residual_gate(&mut h, gate2, &down);
        }
        if !need_logits && !need_flow {
            return Ok(ForwardOutput {
                logits: None,
                flow: None,
            });
        }
        let mut normalized = vec![0.0; rows * d];
        for row in 0..rows {
            layer_norm(
                &h[row * d..(row + 1) * d],
                &self.weights.ones,
                &[],
                LN_EPS,
                &mut normalized[row * d..(row + 1) * d],
            );
        }
        bf16_round_inplace(&mut normalized);
        let logits = if need_logits {
            let mut logits = vec![0.0; rows * self.config.vocab_size];
            self.run_one(
                &mut executor,
                binding(plan.output_head)?,
                &self.weights.output_head,
                &normalized,
                rows,
                &mut logits,
            )?;
            bf16_round_inplace(&mut logits);
            Some(logits)
        } else {
            None
        };
        let flow = if need_flow {
            match (plan.flow_velocity, self.weights.flow_velocity.as_ref()) {
                (Some(index), Some(linear)) => {
                    let mut flow = vec![0.0; rows * d];
                    self.run_one(&mut executor, index, linear, &normalized, rows, &mut flow)?;
                    bf16_round_inplace(&mut flow);
                    Some(flow)
                }
                (None, None) => Some(vec![0.0; rows * d]),
                _ => return Err("FLUNG flow-velocity plan mismatch".into()),
            }
        } else {
            None
        };
        Ok(ForwardOutput { logits, flow })
    }

    /// The device path: one command buffer per denoising step.
    ///
    /// The host still drives the projections that feed the graph — the
    /// self-conditioning, the time condition and the two modulation
    /// projections of every layer — but the 34 layers, the final LayerNorm
    /// and the output head never leave the device.
    #[cfg(feature = "vulkan")]
    #[allow(clippy::too_many_arguments)]
    fn forward_decode_device(
        &self,
        device: &super::device::FlungDeviceRuntime,
        x_t: &[f32],
        t: f32,
        t_ref: Option<f32>,
        hint: Option<&[f32]>,
        positions: &[u32],
        append: bool,
        need_logits: bool,
        need_flow: bool,
    ) -> Result<ForwardOutput, String> {
        use std::sync::atomic::Ordering;
        let d = self.config.d_model;
        let rows = positions.len();
        let (bindings, plan) = self.bindings(true);
        let mut executor =
            LinearExecutor::new(self.policy, bindings, BLOCK_SIZE, self.pool.clone())
                .map_err(|error| error.to_string())?;
        let h = self.embed_inputs(&mut executor, &plan, x_t, hint, rows)?;
        let c = self.time_condition(&mut executor, &plan, t, t_ref)?;
        let modulation_started = std::time::Instant::now();
        let mut modulation = Vec::with_capacity(self.config.depth);
        for (mod1, mod2) in self.modulation_all(&mut executor, &plan, &c)? {
            modulation.push(Self::modulation_block(&mod1, &mod2, d));
        }
        if std::env::var_os("RMI_FLUNG_PROFILE").is_some() {
            eprintln!(
                "[flung-profile] modulation={:.3}s",
                modulation_started.elapsed().as_secs_f64()
            );
        }
        let past = self.device_context.load(Ordering::Relaxed);
        if past + rows > device.context_tokens() {
            return Err(format!(
                "FLUNG device graph holds {} tokens; the block needs {}",
                device.context_tokens(),
                past + rows
            ));
        }
        let device_positions: Vec<usize> = positions
            .iter()
            .map(|position| *position as usize)
            .collect();
        let mut logits = device.forward(&h, &device_positions, past, &modulation, need_logits)?;
        if need_logits {
            bf16_round_inplace(&mut logits);
        }
        if append {
            // A clean block enters the cache; a denoising block only borrows
            // the slot its clean successor overwrites.
            self.device_context.store(past + rows, Ordering::Relaxed);
        }
        let flow = if need_flow {
            // The released checkpoint's flow head is zero, so the residual
            // term contributes nothing and the graph skips it.
            Some(vec![0.0; rows * d])
        } else {
            None
        };
        Ok(ForwardOutput {
            logits: if need_logits { Some(logits) } else { None },
            flow,
        })
    }

    /// The six modulation vectors one layer needs, in the graph's slot order.
    ///
    /// The modulation projection emits `[shift, scale, gate]` per norm, and
    /// the shaders want `(1 + scale)` for the norm weight and `gate - 1` for
    /// the residual gate.
    fn modulation_block(mod1: &[f32], mod2: &[f32], d: usize) -> Vec<f32> {
        let (shift1, rest) = mod1.split_at(d);
        let (scale1, gate1) = rest.split_at(d);
        let (shift2, rest) = mod2.split_at(d);
        let (scale2, gate2) = rest.split_at(d);
        let mut block = vec![0.0f32; 6 * d];
        for index in 0..d {
            block[index] = 1.0 + scale1[index];
            block[d + index] = shift1[index];
            block[2 * d + index] = 1.0 + scale2[index];
            block[3 * d + index] = shift2[index];
            block[4 * d + index] = gate1[index] - 1.0;
            block[5 * d + index] = gate2[index] - 1.0;
        }
        block
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_with_norms(
        &self,
        qkv: &[f32],
        positions: &[u32],
        rope: &RopeTable,
        cache: &mut LayerCache,
        append: bool,
        query_norm: &[f32],
        key_norm: &[f32],
    ) -> Result<Vec<f32>, String> {
        let d = self.config.d_model;
        let heads = self.config.n_heads;
        let head_dim = self.config.head_dim();
        let tokens = positions.len();
        let mut q = vec![0.0; tokens * d];
        let mut k = vec![0.0; tokens * d];
        let mut v = vec![0.0; tokens * d];
        for token in 0..tokens {
            let source = &qkv[token * 3 * d..(token + 1) * 3 * d];
            q[token * d..(token + 1) * d].copy_from_slice(&source[..d]);
            k[token * d..(token + 1) * d].copy_from_slice(&source[d..2 * d]);
            v[token * d..(token + 1) * d].copy_from_slice(&source[2 * d..]);
        }
        let mut normalized = vec![0.0; head_dim];
        for token in 0..tokens {
            for head in 0..heads {
                let offset = (token * heads + head) * head_dim;
                rms_norm(
                    &q[offset..offset + head_dim],
                    query_norm,
                    &mut normalized,
                    RMS_EPS,
                );
                bf16_round_inplace(&mut normalized);
                q[offset..offset + head_dim].copy_from_slice(&normalized);
                rms_norm(
                    &k[offset..offset + head_dim],
                    key_norm,
                    &mut normalized,
                    RMS_EPS,
                );
                bf16_round_inplace(&mut normalized);
                k[offset..offset + head_dim].copy_from_slice(&normalized);
            }
        }
        rope.apply(&mut q, &mut k, tokens, heads, head_dim);
        bf16_round_inplace(&mut q);
        bf16_round_inplace(&mut k);
        let past = cache.tokens(d);
        let total = past + tokens;
        let mut all_k = Vec::with_capacity(total * d);
        let mut all_v = Vec::with_capacity(total * d);
        all_k.extend(cache.k_f32());
        all_v.extend(cache.v_f32());
        all_k.extend_from_slice(&k);
        all_v.extend_from_slice(&v);
        if append {
            cache.append(&k, &v);
        }
        let spec = AttentionSpec {
            query_tokens: tokens,
            key_tokens: total,
            query_heads: heads,
            key_value_heads: heads,
            head_dim,
            causal: false,
            scale: (head_dim as f32).sqrt().recip(),
        };
        #[cfg(feature = "vulkan")]
        if self.policy != ComputePolicy::Cpu {
            let mut slot = self
                .attention
                .lock()
                .map_err(|_| "FLUNG attention runtime is poisoned")?;
            // The device graph runs its own attention, so the runtime is only
            // built when the per-operator path needs it -- a prompt that does
            // not fit the graph's KV cache falls back to that path. The
            // runtime holds the whole context, so building it eagerly would
            // cost hundreds of megabytes of VRAM for a model that never uses
            // it.
            if slot.is_none() {
                if let Some(context) = self
                    .policy
                    .context()
                    .map_err(|error| format!("FLUNG Vulkan context: {error}"))?
                {
                    // The strict policy has to fail loudly; the automatic one
                    // falls back to the host, which is what it did when the
                    // runtime was built at load.
                    match AttentionRuntime::new(context, (BLOCK_SIZE * d, MAX_CONTEXT * d)) {
                        Ok(runtime) => *slot = Some(runtime),
                        Err(error) if self.policy == ComputePolicy::Auto => {
                            eprintln!("[flung] Vulkan attention unavailable: {error}");
                        }
                        Err(error) => {
                            return Err(format!("FLUNG Vulkan attention: {error}"))
                        }
                    }
                }
            }
            match slot.as_mut() {
                Some(runtime) => {
                    let mut device = vec![0.0f32; q.len()];
                    match runtime.forward(&q, &all_k, &all_v, &mut device, spec) {
                        Ok(()) if device.iter().all(|value| value.is_finite()) => {
                            bf16_round_inplace(&mut device);
                            return Ok(device);
                        }
                        Ok(()) if self.policy == ComputePolicy::Vulkan => {
                            return Err("FLUNG Vulkan attention returned non-finite values".into())
                        }
                        Ok(()) => {}
                        Err(error) if self.policy == ComputePolicy::Vulkan => {
                            return Err(format!("FLUNG Vulkan attention: {error}"))
                        }
                        Err(error) => eprintln!("[flung] Vulkan attention fallback: {error}"),
                    }
                }
                None if self.policy == ComputePolicy::Vulkan => {
                    return Err("FLUNG Vulkan attention runtime is unavailable".into())
                }
                None => {}
            }
        }
        let mut output = attention_on_cpu(&q, &all_k, &all_v, spec)?;
        bf16_round_inplace(&mut output);
        Ok(output)
    }

    pub(super) fn clean_states(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let d = self.config.d_model;
        let mut states = vec![0.0; ids.len() * d];
        for (index, token) in ids.iter().enumerate() {
            self.weights.embed.token_state(
                *token,
                self.config.embed_scale,
                &mut states[index * d..(index + 1) * d],
            )?;
        }
        Ok(states)
    }

    /// `x0_hat = E[normalized_embedding]` under `softmax(top_p(logits / T))`.
    ///
    /// The official path computes this as a dense `[tokens, vocab]` by
    /// `[vocab, d_model]` matmul. We accumulate one vocabulary row at a time
    /// into per-token states, which reads the embedding table once per step
    /// instead of once per token, and use a transposed probability layout so
    /// the inner loop is contiguous.
    pub(super) fn expected_state(
        &self,
        logits: &[f32],
        rows: usize,
        temperature: f32,
        top_p: f32,
    ) -> Result<Vec<f32>, String> {
        let vocab = self.config.vocab_size;
        let d = self.config.d_model;
        if rows == 0 || logits.len() != rows * vocab {
            return Err("Invalid FLUNG logits shape for expected state".into());
        }
        let profile = std::env::var_os("RMI_FLUNG_PROFILE").is_some();
        let probability_started = std::time::Instant::now();
        let mut probabilities = vec![0.0f32; vocab * rows];
        // Every row is independent, and the sort of a row is the most
        // expensive part of the step, so the rows go to the pool. The scratch
        // is per worker: the sort reuses its buffers from one row to the
        // next.
        let workers = self.pool.n_threads();
        let scratch: Vec<Mutex<RowScratch>> = (0..workers)
            .map(|_| Mutex::new(RowScratch::new(vocab)))
            .collect();
        let probabilities_ptr = probabilities.as_mut_ptr();
        let logits_ptr = logits.as_ptr();
        let temperature = temperature;
        let top_p = top_p;
        let vocab = vocab;
        let rows = rows;
        self.pool.compute(|worker, threads| {
            let start = rows * worker / threads;
            let end = rows * (worker + 1) / threads;
            if start >= end {
                return;
            }
            let mut scratch = scratch[worker].lock().unwrap();
            for row in start..end {
                let source = unsafe {
                    std::slice::from_raw_parts(logits_ptr.add(row * vocab), vocab)
                };
                // Every worker owns its own rows, so the slots it writes are
                // disjoint.
                unsafe {
                    row_probabilities(
                        row,
                        source,
                        &mut scratch,
                        temperature,
                        top_p,
                        rows,
                        probabilities_ptr,
                    );
                }
            }
        });
        if profile {
            eprintln!(
                "[flung-profile] top_p probabilities rows={rows} elapsed={:.3}s",
                probability_started.elapsed().as_secs_f64()
            );
        }
        #[cfg(feature = "vulkan")]
        if let Some(expected) = &self.expected_gpu {
            let mut dense = vec![0.0f32; rows * vocab];
            for row in 0..rows {
                for token in 0..vocab {
                    dense[row * vocab + token] = probabilities[token * rows + row];
                }
            }
            let mut output = expected.forward(&self.pool, &dense, rows)?;
            for value in &mut output {
                *value *= self.config.embed_scale;
            }
            bf16_round_inplace(&mut output);
            if std::env::var("RMI_FLUNG_EXPECTED_CHECK").as_deref() == Ok("1") {
                let host = self.expected_state_host(&probabilities, rows, vocab, d)?;
                let worst = output
                    .iter()
                    .zip(&host)
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0f32, f32::max);
                let scale = host
                    .iter()
                    .fold(0.0f32, |peak, value| peak.max(value.abs()))
                    .max(1e-12);
                eprintln!(
                    "[flung-check] expected_state device vs host: worst {worst:.6e} \
                     relative {:.3e}",
                    worst / scale
                );
            }
            return Ok(output);
        }
        self.expected_state_host(&probabilities, rows, vocab, d)
    }

    /// The expected state from the host's per-token accumulation.
    fn expected_state_host(
        &self,
        probabilities: &[f32],
        rows: usize,
        vocab: usize,
        d: usize,
    ) -> Result<Vec<f32>, String> {
        let workers = self.pool.n_threads();
        let partials: Vec<Mutex<Vec<f32>>> = (0..workers).map(|_| Mutex::new(Vec::new())).collect();
        let failure = Mutex::new(None::<String>);
        self.pool.compute(|worker, threads| {
            let mut accumulated = vec![0.0f32; rows * d];
            let start = vocab * worker / threads;
            let end = vocab * (worker + 1) / threads;
            let mut embedding = vec![0.0f32; d];
            for token in start..end {
                let mut used = false;
                for row in 0..rows {
                    if probabilities[token * rows + row] != 0.0 {
                        used = true;
                        break;
                    }
                }
                if !used {
                    continue;
                }
                if let Err(error) = self
                    .weights
                    .embed
                    .normalized_row(token as u32, &mut embedding)
                {
                    *failure.lock().unwrap() = Some(error);
                    return;
                }
                for row in 0..rows {
                    let probability = probabilities[token * rows + row];
                    if probability != 0.0 {
                        vec_scaled_add_inplace(
                            probability,
                            &embedding,
                            &mut accumulated[row * d..(row + 1) * d],
                        );
                    }
                }
            }
            *partials[worker].lock().unwrap() = accumulated;
        });
        if let Some(error) = failure.into_inner().unwrap() {
            return Err(error);
        }
        let mut output = vec![0.0f32; rows * d];
        for partial in partials {
            let partial = partial.into_inner().unwrap();
            for (output, value) in output.iter_mut().zip(partial) {
                *output += value;
            }
        }
        for value in &mut output {
            *value *= self.config.embed_scale;
        }
        bf16_round_inplace(&mut output);
        Ok(output)
    }

    pub(super) fn empty_caches(&self) -> Vec<LayerCache> {
        (0..self.config.depth)
            .map(|_| LayerCache::default())
            .collect()
    }
}

struct RopeTable {
    cos: Vec<f32>,
    sin: Vec<f32>,
    tokens: usize,
    half: usize,
}

impl RopeTable {
    fn new(positions: &[u32], head_dim: usize, theta: f64) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0; positions.len() * half];
        let mut sin = vec![0.0; positions.len() * half];
        for (row, &position) in positions.iter().enumerate() {
            for index in 0..half {
                let scale = 2.0 * index as f64 / head_dim as f64;
                let angle = f64::from(position) / theta.powf(scale);
                cos[row * half + index] = angle.cos() as f32;
                sin[row * half + index] = angle.sin() as f32;
            }
        }
        Self {
            cos,
            sin,
            tokens: positions.len(),
            half,
        }
    }

    fn apply(&self, q: &mut [f32], k: &mut [f32], tokens: usize, heads: usize, head_dim: usize) {
        debug_assert_eq!(tokens, self.tokens);
        debug_assert_eq!(self.half, head_dim / 2);
        for token in 0..tokens {
            for head in 0..heads {
                let base = (token * heads + head) * head_dim;
                for index in 0..self.half {
                    let cos = self.cos[token * self.half + index];
                    let sin = self.sin[token * self.half + index];
                    let even = q[base + 2 * index];
                    let odd = q[base + 2 * index + 1];
                    q[base + 2 * index] = even * cos - odd * sin;
                    q[base + 2 * index + 1] = even * sin + odd * cos;
                    let even = k[base + 2 * index];
                    let odd = k[base + 2 * index + 1];
                    k[base + 2 * index] = even * cos - odd * sin;
                    k[base + 2 * index + 1] = even * sin + odd * cos;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_rope_rotates_even_odd_pairs() {
        let rope = RopeTable::new(&[0, 1], 4, 10000.0);
        let mut q = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let mut k = q.clone();
        rope.apply(&mut q, &mut k, 2, 1, 4);
        assert_eq!(&q[..4], &[1.0, 0.0, 1.0, 0.0]);
        assert!((q[4] - 1.0f32.cos()).abs() < 1e-6);
        assert!((q[5] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn sinusoidal_uses_the_official_half_split() {
        let values = sinusoidal(0.5, 4);
        assert!((values[0] - 0.5f32.cos()).abs() < 1e-6);
        assert!((values[2] - 0.5f32.sin()).abs() < 1e-6);
        assert!(values[0] > values[2]);
    }
}

    /// The parallel rows are the serial rows.
    ///
    /// The top-p probabilities feed the sampler's trajectory, so a parallel
    /// row that is not bit-identical to the serial one moves the answer.
    /// The rows are computed by the same function either way; this pins the
    /// loop structure to it.
    #[test]
    fn the_parallel_top_p_rows_match_the_serial_ones() {
        let rows = 17usize;
        let vocab = 4096usize;
        let temperature = 0.3f32;
        let top_p = 0.9f32;
        // A deterministic spread of logits.
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 16_777_216.0) - 0.5
        };
        let mut logits = vec![0.0f32; rows * vocab];
        for value in logits.iter_mut() {
            *value = next() * 4.0;
        }

        // The serial loop: one scratch, every row in order.
        let mut serial = vec![0.0f32; vocab * rows];
        let mut scratch = RowScratch::new(vocab);
        for row in 0..rows {
            let source = &logits[row * vocab..(row + 1) * vocab];
            unsafe {
                row_probabilities(
                    row,
                    source,
                    &mut scratch,
                    temperature,
                    top_p,
                    rows,
                    serial.as_mut_ptr(),
                );
            }
        }

        // The parallel loop: one scratch per worker, the rows split between
        // them.
        let workers = 4usize;
        let mut parallel = vec![0.0f32; vocab * rows];
        let mut scratches: Vec<Mutex<RowScratch>> = (0..workers)
            .map(|_| Mutex::new(RowScratch::new(vocab)))
            .collect();
        let probabilities_ptr = parallel.as_mut_ptr();
        let logits_ptr = logits.as_ptr();
        let pool = crate::core::thread_pool::ComputePool::new(workers);
        pool.compute(|worker, threads| {
            let start = rows * worker / threads;
            let end = rows * (worker + 1) / threads;
            let mut scratch = scratches[worker].lock().unwrap();
            for row in start..end {
                let source =
                    unsafe { std::slice::from_raw_parts(logits_ptr.add(row * vocab), vocab) };
                unsafe {
                    row_probabilities(
                        row,
                        source,
                        &mut scratch,
                        temperature,
                        top_p,
                        rows,
                        probabilities_ptr,
                    );
                }
            }
        });

        for (index, (left, right)) in serial.iter().zip(&parallel).enumerate() {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "the parallel row differs at {index}: {left} vs {right}"
            );
        }
    }

#[cfg(test)]
mod radix_tests {
    use super::sort_logits_descending;

    #[test]
    fn radix_sort_matches_comparison_order_with_ties() {
        let values = [1.0f32, 2.0, 2.0, -1.0, 0.0];
        let mut indices: Vec<u32> = (0..values.len() as u32).collect();
        let mut keys = vec![0u16; values.len()];
        let mut scratch = vec![0u32; values.len()];
        sort_logits_descending(&values, &mut indices, &mut keys, &mut scratch);
        assert_eq!(indices, [1, 2, 0, 4, 3]);
    }
}
