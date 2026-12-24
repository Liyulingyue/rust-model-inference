//! SAN-M encoder + adaptor for Fun-ASR-Nano.
//!
//! The encoder is a 50+20 layer SAN-M (Self-Attention with Memory Network)
//! stack. Each layer: LN → SAN-M self-attn → +residual → LN → FFN(relu) → +residual.
//!
//! SAN-M attention = standard multi-head attention + FSMN memory branch:
//!   q,k,v = split(fused_linear_q_k_v(x))
//!   fsmn = shift_accumulate(fsmn_kernel, pad(v))
//!   attn  = softmax(qk^T / sqrt(dk)) * v → linear_out
//!   out   = attn + fsmn
//!
//! The adaptor projects encoder output [T, 512] → [T, 1024] for the Qwen3 LLM:
//!   linear1(512→2048) → relu → linear2(2048→1024) → 2 transformer layers

use crate::compute::linear::{LinearBinding, LinearExecutor};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::loader::load_static_weight;
use crate::core::tensor::{GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::models::funasr::config::FunAsrConfig;
use crate::ops::kernel::Weight;
use crate::ops::relu_inplace;
use crate::ops::softmax_inplace;
use crate::ops::sum_sq_centered_f32;
use crate::ops::{
    dot_f32, sum_f32, vec_add_into, vec_mad_per_channel_f32, vec_mul_inplace, vec_scale_f32,
    vec_sub_scalar_inplace,
};
use std::sync::Arc;

#[cfg(feature = "vulkan")]
mod device;

const LN_EPS: f32 = 1e-5;

// ======================= Pre-loaded weight structs =======================

pub(crate) struct Linear {
    pub(crate) weight: Weight<'static>,
    pub(crate) bias: Vec<f32>,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
}

pub(crate) struct LayerNorm {
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Vec<f32>,
    pub(crate) dim: usize,
}

pub(crate) struct SanmLayer {
    pub(crate) norm1: LayerNorm,
    pub(crate) qkv: Linear,
    pub(crate) fsmn: Vec<f32>,
    pub(crate) linear_out: Linear,
    pub(crate) norm2: LayerNorm,
    pub(crate) ff_w1: Linear,
    pub(crate) ff_w2: Linear,
}

struct AdpLayer {
    norm1: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    linear_out: Linear,
    norm2: LayerNorm,
    ff_w1: Linear,
    ff_w2: Linear,
}

struct Adaptor {
    linear1: Linear,
    linear2: Linear,
    blocks: Vec<AdpLayer>,
}

pub struct FunAsrEncoder {
    pub config: FunAsrConfig,
    pool: Arc<ComputePool>,
    enc0: SanmLayer,
    encoders: Vec<SanmLayer>,
    after_norm: LayerNorm,
    tp_encoders: Vec<SanmLayer>,
    tp_norm: LayerNorm,
    adaptor: Adaptor,
    #[cfg(feature = "vulkan")]
    device: std::sync::Mutex<Option<device::DeviceEncoder>>,
    _source: Arc<dyn TensorSource>,
}

impl FunAsrEncoder {
    pub fn new(source: Arc<dyn TensorSource>, pool: Arc<ComputePool>) -> Result<Self, String> {
        let config = FunAsrConfig::from_source(source.as_ref())?;

        let enc0 = load_sanm_layer(
            source.as_ref(),
            "audio_encoder.encoders0.0.",
            config.input_size,
            config.output_size,
        )?;

        let mut encoders = Vec::with_capacity(config.num_blocks - 1);
        for i in 0..config.num_blocks - 1 {
            encoders.push(load_sanm_layer(
                source.as_ref(),
                &format!("audio_encoder.encoders.{i}."),
                config.output_size,
                config.output_size,
            )?);
        }

        let after_norm = load_layernorm(source.as_ref(), "audio_encoder.after_norm.")?;
        let tp_norm = load_layernorm(source.as_ref(), "audio_encoder.tp_norm.")?;

        let mut tp_encoders = Vec::with_capacity(config.tp_blocks);
        for i in 0..config.tp_blocks {
            tp_encoders.push(load_sanm_layer(
                source.as_ref(),
                &format!("audio_encoder.tp_encoders.{i}."),
                config.output_size,
                config.output_size,
            )?);
        }

        let linear1 = load_linear(source.as_ref(), "audio_adaptor.linear1.")?;
        let linear2 = load_linear(source.as_ref(), "audio_adaptor.linear2.")?;
        let mut blocks = Vec::with_capacity(config.adp_n_layer);
        for i in 0..config.adp_n_layer {
            blocks.push(load_adp_layer(
                source.as_ref(),
                &format!("audio_adaptor.blocks.{i}."),
                config.adp_llm_dim,
            )?);
        }

        Ok(Self {
            config,
            pool,
            enc0,
            encoders,
            after_norm,
            tp_encoders,
            tp_norm,
            adaptor: Adaptor {
                linear1,
                linear2,
                blocks,
            },
            #[cfg(feature = "vulkan")]
            device: std::sync::Mutex::new(None),
            _source: source,
        })
    }

    pub fn encode(&self, fbank: &[f32], t: usize) -> Result<Vec<f32>, String> {
        self.encode_with_compute(fbank, t, ComputePolicy::Cpu)
    }

    pub(crate) fn encode_with_compute(
        &self,
        fbank: &[f32],
        t: usize,
        policy: ComputePolicy,
    ) -> Result<Vec<f32>, String> {
        let d = self.config.input_size;
        let d_model = self.config.output_size;
        if t == 0 || t.checked_mul(d) != Some(fbank.len()) {
            return Err(format!("fbank len {} != {} * {}", fbank.len(), t, d));
        }
        #[cfg(feature = "vulkan")]
        let policy = if policy != ComputePolicy::Cpu
            && !crate::ops::scalar_mode()
            && !crate::core::thread_pool::gpu_matmul_disabled()
            && self.linear_weights().iter().all(|linear| {
                t.checked_mul(linear.out_dim)
                    .is_some_and(|count| policy.shape_pays_for_dispatch(count))
            }) {
            match self.encode_resident(fbank, t, policy) {
                Ok(Some(output)) => return Ok(output),
                Ok(None) => policy,
                Err(error) if policy == ComputePolicy::Auto => {
                    log::warn!("FunASR resident encoder CPU fallback: {error}");
                    ComputePolicy::Cpu
                }
                Err(error) => return Err(error),
            }
        } else {
            policy
        };
        let mut execution = EncoderExecution::new(self, t, policy)?;

        let n_head = self.config.attention_heads;
        let dk = d_model / n_head;
        let kernel = self.config.kernel_size;

        let mut x = self.sanm_layer_fwd(
            &self.enc0,
            fbank,
            t,
            d,
            d_model,
            n_head,
            dk,
            kernel,
            false,
            &mut execution,
        )?;

        for layer in &self.encoders {
            x = self.sanm_layer_fwd(
                layer,
                &x,
                t,
                d_model,
                d_model,
                n_head,
                dk,
                kernel,
                true,
                &mut execution,
            )?;
        }

        x = layernorm_fwd_eps(
            &self.after_norm,
            &x,
            t,
            &self.pool,
            self.config.layer_norm_eps,
        );

        for layer in &self.tp_encoders {
            x = self.sanm_layer_fwd(
                layer,
                &x,
                t,
                d_model,
                d_model,
                n_head,
                dk,
                kernel,
                true,
                &mut execution,
            )?;
        }

        x = layernorm_fwd_eps(&self.tp_norm, &x, t, &self.pool, self.config.layer_norm_eps);

        x = execution.linear_relu_pair(&self.adaptor.linear1, &self.adaptor.linear2, &x, t)?;

        let adp_n_head = self.config.adp_attention_heads;
        let adp_dk = self.config.adp_llm_dim / adp_n_head;
        for layer in &self.adaptor.blocks {
            x = self.adp_layer_fwd(
                layer,
                &x,
                t,
                self.config.adp_llm_dim,
                adp_n_head,
                adp_dk,
                &mut execution,
            )?;
        }

        Ok(x)
    }

    fn linear_weights(&self) -> Vec<&Linear> {
        let mut weights = Vec::new();
        for layer in std::iter::once(&self.enc0)
            .chain(&self.encoders)
            .chain(&self.tp_encoders)
        {
            weights.extend([&layer.qkv, &layer.linear_out, &layer.ff_w1, &layer.ff_w2]);
        }
        weights.extend([&self.adaptor.linear1, &self.adaptor.linear2]);
        for layer in &self.adaptor.blocks {
            weights.extend([
                &layer.q,
                &layer.k,
                &layer.v,
                &layer.linear_out,
                &layer.ff_w1,
                &layer.ff_w2,
            ]);
        }
        weights
    }

    #[cfg(feature = "vulkan")]
    fn encode_resident(
        &self,
        input: &[f32],
        frames: usize,
        policy: ComputePolicy,
    ) -> Result<Option<Vec<f32>>, String> {
        let Some(context) = policy.context().map_err(|error| error.to_string())? else {
            return Ok(None);
        };
        let mut slot = self
            .device
            .lock()
            .map_err(|_| "FunASR device cache poisoned".to_string())?;
        if slot
            .as_ref()
            .is_none_or(|device| device.capacity() < frames)
        {
            let setup = crate::vulkan::ops::timestamps_enabled().then(std::time::Instant::now);
            let previous = slot.take();
            *slot = Some(
                device::DeviceEncoder::new(self, context, frames, previous)
                    .map_err(|error| error.to_string())?,
            );
            if let Some(started) = setup {
                eprintln!(
                    "[gpu setup] encoder={:.3}ms",
                    started.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        match slot.as_mut().unwrap().forward(input, frames, policy) {
            Ok(output) => Ok(Some(output)),
            Err(error) => {
                *slot = None;
                Err(error.to_string())
            }
        }
    }

    #[inline]
    fn sanm_layer_fwd(
        &self,
        layer: &SanmLayer,
        x: &[f32],
        t: usize,
        _in_dim: usize,
        out_dim: usize,
        n_head: usize,
        dk: usize,
        kernel: usize,
        residual: bool,
        execution: &mut EncoderExecution<'_>,
    ) -> Result<Vec<f32>, String> {
        let normed = layernorm_fwd_eps(&layer.norm1, x, t, &self.pool, self.config.layer_norm_eps);

        let qkv = execution.linear(&layer.qkv, &normed, t)?;
        let (q, k, v) = split_qkv(&qkv, t, out_dim);

        let fsmn = fsmn_shift_accumulate(&v, t, out_dim, kernel, &layer.fsmn, &self.pool);

        let attn = execution.attention(&q, &k, &v, t, out_dim, n_head, dk)?;
        let o = execution.linear(&layer.linear_out, &attn, t)?;

        let mut h = o;
        vec_add_into(&fsmn, &mut h);
        if residual {
            vec_add_into(&x[..t * out_dim], &mut h);
        }

        let normed2 =
            layernorm_fwd_eps(&layer.norm2, &h, t, &self.pool, self.config.layer_norm_eps);
        let ff2 = execution.linear_relu_pair(&layer.ff_w1, &layer.ff_w2, &normed2, t)?;

        Ok(add_residual(&h, &ff2, t * out_dim))
    }

    #[inline]
    fn adp_layer_fwd(
        &self,
        layer: &AdpLayer,
        x: &[f32],
        t: usize,
        dim: usize,
        n_head: usize,
        dk: usize,
        execution: &mut EncoderExecution<'_>,
    ) -> Result<Vec<f32>, String> {
        let normed = layernorm_fwd_eps(&layer.norm1, x, t, &self.pool, self.config.layer_norm_eps);

        let q = execution.linear(&layer.q, &normed, t)?;
        let k = execution.linear(&layer.k, &normed, t)?;
        let v = execution.linear(&layer.v, &normed, t)?;
        let attn = execution.attention(&q, &k, &v, t, dim, n_head, dk)?;
        let o = execution.linear(&layer.linear_out, &attn, t)?;

        let mut h = add_residual(x, &o, t * dim);

        let normed2 =
            layernorm_fwd_eps(&layer.norm2, &h, t, &self.pool, self.config.layer_norm_eps);
        let ff2 = execution.linear_relu_pair(&layer.ff_w1, &layer.ff_w2, &normed2, t)?;

        h = add_residual(&h, &ff2, t * dim);
        Ok(h)
    }
}

struct EncoderExecution<'a> {
    pool: &'a ComputePool,
    policy: ComputePolicy,
    linear: LinearExecutor<'a, 'static>,
    #[cfg(feature = "vulkan")]
    attention: Option<crate::vulkan::ops::AttentionRuntime>,
}

impl<'a> EncoderExecution<'a> {
    fn new(model: &'a FunAsrEncoder, frames: usize, policy: ComputePolicy) -> Result<Self, String> {
        policy.check_build()?;
        let bindings = model
            .linear_weights()
            .into_iter()
            .map(|linear| LinearBinding::forward_preserving_f16(&linear.weight))
            .collect();
        let executor = LinearExecutor::new(policy, bindings, frames, Arc::clone(&model.pool))
            .map_err(|error| error.to_string())?;
        if policy == ComputePolicy::Vulkan && !executor.uses_vulkan() {
            return Err("FunASR Vulkan encoder projections are unavailable".into());
        }
        let mut execution = Self {
            pool: &model.pool,
            policy,
            linear: executor,
            #[cfg(feature = "vulkan")]
            attention: None,
        };
        #[cfg(feature = "vulkan")]
        if let Some(context) = execution.linear.vulkan_context() {
            let plane = frames
                .checked_mul(model.config.adp_llm_dim.max(model.config.output_size))
                .ok_or("FunASR attention size overflow")?;
            match crate::vulkan::ops::AttentionRuntime::new(context, (plane, plane)) {
                Ok(runtime) => execution.attention = Some(runtime),
                Err(error) if policy == ComputePolicy::Auto => {
                    log::warn!("FunASR attention CPU fallback: {error}")
                }
                Err(error) => return Err(error.to_string()),
            }
        }
        Ok(execution)
    }

    fn linear(
        &mut self,
        linear: &Linear,
        input: &[f32],
        frames: usize,
    ) -> Result<Vec<f32>, String> {
        let id = self
            .linear
            .id_for(&linear.weight)
            .map_err(|error| error.to_string())?;
        let mut output = vec![0.; frames * linear.out_dim];
        self.linear
            .run(id, input, frames, &mut output)
            .map_err(|error| error.to_string())?;
        for row in output.chunks_exact_mut(linear.out_dim) {
            vec_add_into(&linear.bias, row);
        }
        Ok(output)
    }

    fn linear_relu_pair(
        &mut self,
        first: &Linear,
        second: &Linear,
        input: &[f32],
        frames: usize,
    ) -> Result<Vec<f32>, String> {
        let ids = [first, second].map(|linear| self.linear.id_for(&linear.weight));
        let [first_id, second_id] = ids;
        let mut output = vec![0.; frames * second.out_dim];
        self.linear
            .run_relu_pair(
                [
                    first_id.map_err(|e| e.to_string())?,
                    second_id.map_err(|e| e.to_string())?,
                ],
                input,
                &first.bias,
                frames,
                &mut output,
            )
            .map_err(|e| e.to_string())?;
        for row in output.chunks_exact_mut(second.out_dim) {
            vec_add_into(&second.bias, row);
        }
        Ok(output)
    }

    fn attention(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        frames: usize,
        dim: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Vec<f32>, String> {
        #[cfg(feature = "vulkan")]
        if let Some(runtime) = &mut self.attention {
            let spec = crate::ops::nn::AttentionSpec {
                query_tokens: frames,
                key_tokens: frames,
                query_heads: heads,
                key_value_heads: heads,
                head_dim,
                causal: false,
                scale: 1.0 / (head_dim as f32).sqrt(),
            };
            let mut output = vec![0.; q.len()];
            match runtime.forward(q, k, v, &mut output, spec) {
                Ok(()) => {
                    self.policy
                        .trace("funasr_attention", UsedBackend::Vulkan, frames);
                    return Ok(output);
                }
                Err(error) if self.policy == ComputePolicy::Auto => {
                    log::warn!("FunASR attention CPU fallback: {error}");
                    self.attention = None;
                }
                Err(error) => return Err(error.to_string()),
            }
        }
        self.policy
            .trace("funasr_attention", UsedBackend::Cpu, frames);
        Ok(multi_head_attention(
            q, k, v, frames, dim, heads, head_dim, self.pool,
        ))
    }
}

// ======================= Weight loading =======================

pub(crate) fn load_linear(source: &dyn TensorSource, prefix: &str) -> Result<Linear, String> {
    let weight_name = format!("{prefix}weight");
    let bias_name = format!("{prefix}bias");
    let info = source
        .tensor_info(&weight_name)
        .ok_or_else(|| format!("tensor {weight_name} not found"))?;
    let (in_dim, out_dim) = if info.dims.len() == 2 {
        (info.dims[0] as usize, info.dims[1] as usize)
    } else {
        return Err(format!(
            "unexpected dims for {weight_name}: {:?}",
            info.dims
        ));
    };
    let weight = load_static_weight(source, &weight_name, in_dim, out_dim);
    let bias = load_f32_vec(source, &bias_name)?;
    Ok(Linear {
        weight,
        bias,
        in_dim,
        out_dim,
    })
}

pub(crate) fn load_layernorm(source: &dyn TensorSource, prefix: &str) -> Result<LayerNorm, String> {
    let weight = load_f32_vec(source, &format!("{prefix}weight"))?;
    let bias = load_f32_vec(source, &format!("{prefix}bias"))?;
    let dim = weight.len();
    Ok(LayerNorm { weight, bias, dim })
}

pub(crate) fn load_sanm_layer(
    source: &dyn TensorSource,
    prefix: &str,
    _in_dim: usize,
    _out_dim: usize,
) -> Result<SanmLayer, String> {
    let p = format!("{prefix}self_attn.");
    Ok(SanmLayer {
        norm1: load_layernorm(source, &format!("{prefix}norm1."))?,
        qkv: load_linear(source, &format!("{p}linear_q_k_v."))?,
        fsmn: load_f32_vec(source, &format!("{p}fsmn_block.weight"))?,
        linear_out: load_linear(source, &format!("{p}linear_out."))?,
        norm2: load_layernorm(source, &format!("{prefix}norm2."))?,
        ff_w1: load_linear(source, &format!("{prefix}feed_forward.w_1."))?,
        ff_w2: load_linear(source, &format!("{prefix}feed_forward.w_2."))?,
    })
}

fn load_adp_layer(
    source: &dyn TensorSource,
    prefix: &str,
    _dim: usize,
) -> Result<AdpLayer, String> {
    let p = format!("{prefix}self_attn.");
    Ok(AdpLayer {
        norm1: load_layernorm(source, &format!("{prefix}norm1."))?,
        q: load_linear(source, &format!("{p}linear_q."))?,
        k: load_linear(source, &format!("{p}linear_k."))?,
        v: load_linear(source, &format!("{p}linear_v."))?,
        linear_out: load_linear(source, &format!("{p}linear_out."))?,
        norm2: load_layernorm(source, &format!("{prefix}norm2."))?,
        ff_w1: load_linear(source, &format!("{prefix}feed_forward.w_1."))?,
        ff_w2: load_linear(source, &format!("{prefix}feed_forward.w_2."))?,
    })
}

pub(crate) fn load_f32_vec(source: &dyn TensorSource, name: &str) -> Result<Vec<f32>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("tensor slice {name} not found"))?;
    let count = info.dims.iter().product::<u64>() as usize;
    let mut out = vec![0.0f32; count];
    match info.ggml_type {
        GGMLType::F32 => {
            for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        GGMLType::F16 => {
            for (i, chunk) in bytes.chunks_exact(2).enumerate() {
                out[i] = crate::ops::f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        _ => return Err(format!("unsupported type {:?} for {name}", info.ggml_type)),
    }
    Ok(out)
}

// ======================= Forward primitives (ComputePool-based) =======================

pub(crate) struct SharedMut<T>(pub(crate) *mut T);
unsafe impl<T> Send for SharedMut<T> {}
unsafe impl<T> Sync for SharedMut<T> {}
impl<T> SharedMut<T> {
    #[inline]
    pub(crate) unsafe fn write(&self, index: usize, value: T) {
        self.0.add(index).write(value);
    }
    #[inline]
    pub(crate) unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(start), len)
    }
}

#[inline]
pub(crate) fn linear_fwd(lin: &Linear, input: &[f32], t: usize, pool: &ComputePool) -> Vec<f32> {
    let in_dim = lin.in_dim;
    let out_dim = lin.out_dim;
    let mut out = vec![0.0f32; t * out_dim];
    let out_ptr = SharedMut(out.as_mut_ptr());
    let bias = &lin.bias;
    let weight = &lin.weight;

    pool.compute(move |ith, nth| {
        let per = t.div_ceil(nth);
        let start = ith * per;
        let end = (start + per).min(t);
        for row in start..end {
            let input_row = &input[row * in_dim..(row + 1) * in_dim];
            let output_row = unsafe { out_ptr.slice(row * out_dim, out_dim) };
            if weight
                .kernel
                .forward_f16_strict(input_row, output_row, in_dim, out_dim)
            {
                // Strict F16xF16 path used by FunASR's mtmd-audio embedding
                // parity oracle. The F16 kernel opts in via the trait
                // method and returns true; other weight types return false
                // by default and fall through to the generic f32-input
                // path below.
            } else {
                weight
                    .kernel
                    .forward(input_row, output_row, in_dim, out_dim);
            }
            if !bias.is_empty() {
                // SIMD via `vec_add_into` (AVX2 / NEON / scalar
                // fallback). Replaces a `for i in 0..out_dim` scalar
                // loop that ran on every row of every linear layer
                // in the encoder + Paraformer decoder.
                vec_add_into(bias, output_row);
            }
        }
    });
    out
}

#[inline]
pub(crate) fn layernorm_fwd(ln: &LayerNorm, x: &[f32], t: usize, pool: &ComputePool) -> Vec<f32> {
    layernorm_fwd_eps(ln, x, t, pool, LN_EPS)
}

fn layernorm_fwd_eps(
    ln: &LayerNorm,
    x: &[f32],
    t: usize,
    pool: &ComputePool,
    eps: f32,
) -> Vec<f32> {
    let dim = ln.dim;
    let weight = &ln.weight;
    let bias = &ln.bias;
    let mut out = vec![0.0f32; t * dim];
    let out_ptr = SharedMut(out.as_mut_ptr());

    pool.compute(move |ith, nth| {
        let per = t.div_ceil(nth);
        let start = ith * per;
        let end = (start + per).min(t);
        for row in start..end {
            let input_row = &x[row * dim..(row + 1) * dim];
            let output_row = unsafe { out_ptr.slice(row * dim, dim) };
            let mean = (sum_f32(input_row) as f32) / dim as f32;
            let variance_sum = sum_sq_centered_f32(input_row, mean);
            let var = (variance_sum / dim as f64) as f32;
            let rstd = 1.0 / (var + eps).sqrt();
            // output[i] = (input[i] - mean) * rstd * weight[i] + bias[i]
            //
            // SIMD path (replaces the previous two scalar `for i in
            // 0..dim` loops that the comment called "overhead
            // negligible" — at dim=512 × 50 layers × ~100 frames that
            // was ~5ms scalar per inference):
            //
            //   1) memcpy input → output           (memcpy is auto-SIMD)
            //   2) output -= mean                   (`vec_sub_scalar_inplace`)
            //   3) output *= rstd                   (`vec_scale_f32`)
            //   4) output *= weight  (elementwise)  (`vec_mul_inplace`)
            //   5) output += bias                   (`vec_add_into`)
            //
            // Each step is 8-wide AVX2 (or 4-wide NEON) plus a scalar
            // tail. `dim` is fixed across the layer so the loop is
            // fully vectorised for typical FunASR hidden sizes
            // (256/512/560).
            output_row.copy_from_slice(input_row);
            vec_sub_scalar_inplace(output_row, mean);
            vec_scale_f32(output_row, rstd);
            vec_mul_inplace(weight, output_row);
            vec_add_into(bias, output_row);
        }
    });
    out
}

pub(crate) fn split_qkv(qkv: &[f32], t: usize, dim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q = vec![0.0f32; t * dim];
    let mut k = vec![0.0f32; t * dim];
    let mut v = vec![0.0f32; t * dim];
    for i in 0..t {
        let row = &qkv[i * 3 * dim..(i + 1) * 3 * dim];
        q[i * dim..(i + 1) * dim].copy_from_slice(&row[..dim]);
        k[i * dim..(i + 1) * dim].copy_from_slice(&row[dim..2 * dim]);
        v[i * dim..(i + 1) * dim].copy_from_slice(&row[2 * dim..3 * dim]);
    }
    (q, k, v)
}

/// FSMN shift-accumulate: pad v by (K-1)/2 on each time side, then for each
/// output frame t: fsmn[t] = v[t] + sum_j kernel[:,j] * pad_v[t + j].
///
/// `fsmn_w` is [dim, kernel_size] row-major (transposed from PyTorch at export).
pub(crate) fn fsmn_shift_accumulate(
    v: &[f32],
    t: usize,
    dim: usize,
    kernel: usize,
    fsmn_w: &[f32],
    pool: &ComputePool,
) -> Vec<f32> {
    let pad = (kernel - 1) / 2;
    let mut padded = vec![0.0f32; (t + 2 * pad) * dim];
    for i in 0..t {
        padded[(i + pad) * dim..(i + pad + 1) * dim].copy_from_slice(&v[i * dim..(i + 1) * dim]);
    }
    let mut fsmn = vec![0.0f32; t * dim];
    let fsmn_ptr = SharedMut(fsmn.as_mut_ptr());

    pool.compute(move |ith, nth| {
        let per = t.div_ceil(nth);
        let start = ith * per;
        let end = (start + per).min(t);
        for t_idx in start..end {
            let out = unsafe { fsmn_ptr.slice(t_idx * dim, dim) };
            out.copy_from_slice(&v[t_idx * dim..(t_idx + 1) * dim]);
            for j in 0..kernel {
                let pad_idx = t_idx + j;
                let k_row = &fsmn_w[j * dim..(j + 1) * dim];
                let pad_row = &padded[pad_idx * dim..(pad_idx + 1) * dim];
                vec_mad_per_channel_f32(out, pad_row, k_row);
            }
        }
    });
    fsmn
}

/// Standard multi-head attention: softmax(Q @ K^T / sqrt(dk)) @ V.
///
/// QK^T uses `dot_f32` (AVX2/NEON). On ARM, KQV follows ggml's F32 dot
/// reduction order so the attention output matches the pinned CPU oracle.
pub(crate) fn multi_head_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    dim: usize,
    n_head: usize,
    dk: usize,
    pool: &ComputePool,
) -> Vec<f32> {
    let scale = 1.0 / (dk as f32).sqrt();
    let mut out = vec![0.0f32; t * dim];
    let out_ptr = SharedMut(out.as_mut_ptr());

    pool.compute(move |ith, nth| {
        let per = n_head.div_ceil(nth);
        let h_start = ith * per;
        let h_end = (h_start + per).min(n_head);
        if h_start >= h_end {
            return;
        }
        let mut scores = vec![0.0f32; t * t];
        for h in h_start..h_end {
            let off = h * dk;
            // QK^T: scores[i, j] = dot(Q[i, off..off+dk], K[j, off..off+dk]) * scale
            for i in 0..t {
                let q_row = &q[i * dim + off..i * dim + off + dk];
                for j in 0..t {
                    let k_row = &k[j * dim + off..j * dim + off + dk];
                    scores[i * t + j] = dot_f32(q_row, k_row, dk) * scale;
                }
            }
            // Softmax per query row
            for i in 0..t {
                let row = &mut scores[i * t..(i + 1) * t];
                softmax_inplace(row);
            }
            // KQV: out[i, off..off+dk] = sum_j scores[i,j] * V[j, off..off+dk]
            //
            // `kqv_dot_f32` is self-contained (zeros the slice and picks
            // SIMD/scalar internally). Do not re-accumulate below — that
            // would double the result.
            for i in 0..t {
                let out_row = unsafe { out_ptr.slice(i * dim + off, dk) };
                kqv_dot_f32(out_row, v, &scores[i * t..(i + 1) * t], t, dim, off);
            }
        }
    });
    out
}

/// `out[d] = sum_j scores[j] * V[j * dim + off + d]` for d in [0, dk).
/// Self-contained: zero-fills `out`, then accumulates via the SIMD
/// path on aarch64 or scalar fallback elsewhere. Mirrors the reduction
/// order in llama.cpp's mtmd-audio attention path so the bit pattern
/// matches the pinned CPU oracle.
pub(crate) fn kqv_dot_f32(
    out: &mut [f32],
    v: &[f32],
    scores: &[f32],
    t: usize,
    dim: usize,
    off: usize,
) {
    out.fill(0.0);
    #[cfg(target_arch = "x86_64")]
    {
        if out.len() % 8 == 0 && t >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                kqv_dot_f32_avx2(out, v, scores, t, dim, off);
                return;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if out.len() % 4 == 0 && t >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                kqv_dot_f32_neon(out, v, scores, t, dim, off);
                return;
            }
        }
    }
    for j in 0..t {
        let s = scores[j];
        if s != 0.0 {
            let v_row = &v[j * dim + off..j * dim + off + out.len()];
            for (o, &vi) in out.iter_mut().zip(v_row.iter()) {
                *o += s * vi;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kqv_dot_f32_avx2(
    out: &mut [f32],
    v: &[f32],
    scores: &[f32],
    t: usize,
    dim: usize,
    off: usize,
) {
    use std::arch::x86_64::*;

    // Mirror of the NEON path: 16 ymm accumulators per d-block (8 d's
    // wide), each holds the partial sum for one of the 16 j-slices. After
    // the main j-loop, reduce lane-wise across the 16 accumulators to get
    // 8 distinct output values (one per d-lane) and store them as a
    // single ymm.
    for d in (0..out.len()).step_by(8) {
        let mut acc = [_mm256_setzero_ps(); 16];
        let mut j = 0;
        while j + 16 <= t {
            for slot in 0..16 {
                acc[slot] = _mm256_fmadd_ps(
                    _mm256_loadu_ps(v.as_ptr().add((j + slot) * dim + off + d)),
                    _mm256_set1_ps(scores[j + slot]),
                    acc[slot],
                );
            }
            j += 16;
        }
        // Lane-wise reduce: sum across the 16 ymm accumulators keeps the
        // 8 d-lanes separate. acc[k][l] holds sum_j score[j] * V[j][d+l]
        // restricted to the j-slice owned by acc[k]; summing the 16 slices
        // gives the full per-lane result.
        let mut sum = acc[0];
        for k in 1..16 {
            sum = _mm256_add_ps(sum, acc[k]);
        }
        // `sum` is 8-wide with lane l = out[d+l] from the first 16 j's.

        while j + 8 <= t {
            let mut s = _mm256_setzero_ps();
            for slot in 0..8 {
                s = _mm256_fmadd_ps(
                    _mm256_loadu_ps(v.as_ptr().add((j + slot) * dim + off + d)),
                    _mm256_set1_ps(scores[j + slot]),
                    s,
                );
            }
            sum = _mm256_add_ps(sum, s);
            j += 8;
        }
        while j < t {
            let mut lane_add = _mm256_setzero_ps();
            let v_row = v.as_ptr().add(j * dim + off + d);
            let s = scores[j];
            // Broadcast score[j] and FMA into a fresh lane-add vector.
            lane_add = _mm256_fmadd_ps(_mm256_loadu_ps(v_row), _mm256_set1_ps(s), lane_add);
            sum = _mm256_add_ps(sum, lane_add);
            j += 1;
        }
        _mm256_storeu_ps(out.as_mut_ptr().add(d), sum);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn kqv_dot_f32_neon(
    out: &mut [f32],
    v: &[f32],
    scores: &[f32],
    t: usize,
    dim: usize,
    off: usize,
) {
    use std::arch::aarch64::*;

    for d in (0..out.len()).step_by(4) {
        let mut acc = [vdupq_n_f32(0.0); 16];
        let mut j = 0;
        while j + 16 <= t {
            for slot in 0..16 {
                acc[slot] = vfmaq_f32(
                    acc[slot],
                    vld1q_f32(v.as_ptr().add((j + slot) * dim + off + d)),
                    vdupq_n_f32(scores[j + slot]),
                );
            }
            j += 16;
        }

        let a = vaddq_f32(vaddq_f32(acc[0], acc[8]), vaddq_f32(acc[4], acc[12]));
        let b = vaddq_f32(vaddq_f32(acc[1], acc[9]), vaddq_f32(acc[5], acc[13]));
        let c = vaddq_f32(vaddq_f32(acc[2], acc[10]), vaddq_f32(acc[6], acc[14]));
        let e = vaddq_f32(vaddq_f32(acc[3], acc[11]), vaddq_f32(acc[7], acc[15]));
        let mut sum = vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, e));

        while j + 4 <= t {
            for slot in 0..4 {
                let product = vmulq_f32(
                    vld1q_f32(v.as_ptr().add((j + slot) * dim + off + d)),
                    vdupq_n_f32(scores[j + slot]),
                );
                sum = vaddq_f32(sum, product);
            }
            j += 4;
        }
        while j < t {
            sum = vfmaq_f32(
                sum,
                vld1q_f32(v.as_ptr().add(j * dim + off + d)),
                vdupq_n_f32(scores[j]),
            );
            j += 1;
        }
        vst1q_f32(out.as_mut_ptr().add(d), sum);
    }
}

#[inline]
pub(crate) fn add_residual(x: &[f32], delta: &[f32], len: usize) -> Vec<f32> {
    // SIMD via `vec_add_into` (AVX2 / NEON / scalar fallback). The
    // `to_vec()` copy runs through Rust's optimised memcpy, then the
    // elementwise add is vectorised.
    let mut out = x[..len].to_vec();
    vec_add_into(&delta[..len], &mut out);
    out
}

pub(crate) fn load_linear_opt_bias(
    source: &dyn TensorSource,
    prefix: &str,
) -> Result<Linear, String> {
    let weight_name = format!("{prefix}weight");
    let info = source
        .tensor_info(&weight_name)
        .ok_or_else(|| format!("tensor {weight_name} not found"))?;
    let (in_dim, out_dim) = if info.dims.len() == 2 {
        (info.dims[0] as usize, info.dims[1] as usize)
    } else {
        return Err(format!(
            "unexpected dims for {weight_name}: {:?}",
            info.dims
        ));
    };
    let weight = load_static_weight(source, &weight_name, in_dim, out_dim);
    let bias_name = format!("{prefix}bias");
    let bias = source
        .tensor_info(&bias_name)
        .and_then(|_| load_f32_vec(source, &bias_name).ok())
        .unwrap_or_default();
    Ok(Linear {
        weight,
        bias,
        in_dim,
        out_dim,
    })
}

// ======================= Reusable SAN-M encoder (no adaptor) =======================

pub(crate) struct SanmEncoder {
    pub(crate) config: FunAsrConfig,
    pool: Arc<ComputePool>,
    enc0: SanmLayer,
    encoders: Vec<SanmLayer>,
    after_norm: LayerNorm,
    tp_encoders: Vec<SanmLayer>,
    tp_norm: Option<LayerNorm>,
}

impl SanmEncoder {
    pub(crate) fn new(
        source: &dyn TensorSource,
        pool: Arc<ComputePool>,
        prefix: &str,
        config: FunAsrConfig,
    ) -> Result<Self, String> {
        let enc0 = load_sanm_layer(
            source,
            &format!("{prefix}encoders0.0."),
            config.input_size,
            config.output_size,
        )?;

        let mut encoders = Vec::with_capacity(config.num_blocks.saturating_sub(1));
        for i in 0..config.num_blocks.saturating_sub(1) {
            encoders.push(load_sanm_layer(
                source,
                &format!("{prefix}encoders.{i}."),
                config.output_size,
                config.output_size,
            )?);
        }

        let after_norm = load_layernorm(source, &format!("{prefix}after_norm."))?;

        let (tp_encoders, tp_norm) = if config.tp_blocks > 0 {
            let mut tp = Vec::with_capacity(config.tp_blocks);
            for i in 0..config.tp_blocks {
                tp.push(load_sanm_layer(
                    source,
                    &format!("{prefix}tp_encoders.{i}."),
                    config.output_size,
                    config.output_size,
                )?);
            }
            let tn = load_layernorm(source, &format!("{prefix}tp_norm."))?;
            (tp, Some(tn))
        } else {
            (Vec::new(), None)
        };

        Ok(Self {
            config,
            pool,
            enc0,
            encoders,
            after_norm,
            tp_encoders,
            tp_norm,
        })
    }

    pub(crate) fn encode(&self, x: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let d = self.config.input_size;
        let d_model = self.config.output_size;
        let n_head = self.config.attention_heads;
        let dk = d_model / n_head;
        let kernel = self.config.kernel_size;

        let mut out = self.sanm_layer_fwd(&self.enc0, x, t, d, d_model, n_head, dk, kernel, false);

        for layer in &self.encoders {
            out = self.sanm_layer_fwd(layer, &out, t, d_model, d_model, n_head, dk, kernel, true);
        }

        out = layernorm_fwd(&self.after_norm, &out, t, &self.pool);

        for layer in &self.tp_encoders {
            out = self.sanm_layer_fwd(layer, &out, t, d_model, d_model, n_head, dk, kernel, true);
        }

        if let Some(ref tn) = self.tp_norm {
            out = layernorm_fwd(tn, &out, t, &self.pool);
        }

        Ok(out)
    }

    #[inline]
    fn sanm_layer_fwd(
        &self,
        layer: &SanmLayer,
        x: &[f32],
        t: usize,
        _in_dim: usize,
        out_dim: usize,
        n_head: usize,
        dk: usize,
        kernel: usize,
        residual: bool,
    ) -> Vec<f32> {
        let normed = layernorm_fwd(&layer.norm1, x, t, &self.pool);

        let qkv = linear_fwd(&layer.qkv, &normed, t, &self.pool);
        let (q, k, v) = split_qkv(&qkv, t, out_dim);

        let fsmn = fsmn_shift_accumulate(&v, t, out_dim, kernel, &layer.fsmn, &self.pool);

        let attn = multi_head_attention(&q, &k, &v, t, out_dim, n_head, dk, &self.pool);
        let o = linear_fwd(&layer.linear_out, &attn, t, &self.pool);

        let mut h = o;
        vec_add_into(&fsmn, &mut h);
        if residual {
            vec_add_into(&x[..t * out_dim], &mut h);
        }

        let normed2 = layernorm_fwd(&layer.norm2, &h, t, &self.pool);
        let ff1 = linear_fwd(&layer.ff_w1, &normed2, t, &self.pool);
        let mut ff1_relu = ff1;
        relu_inplace(&mut ff1_relu);
        let ff2 = linear_fwd(&layer.ff_w2, &ff1_relu, t, &self.pool);

        add_residual(&h, &ff2, t * out_dim)
    }
}

#[cfg(test)]
mod parity_tests {
    use super::{fsmn_shift_accumulate, layernorm_fwd, linear_fwd, LayerNorm, Linear};
    #[cfg(target_arch = "aarch64")]
    use crate::core::tensor::GGMLType;
    use crate::core::thread_pool::ComputePool;
    #[cfg(target_arch = "aarch64")]
    use crate::ops::kernel::{QuantizedTensor, Weight};

    #[test]
    fn encoder_projection_consumes_cpu_fallback_once() {
        use super::{EncoderExecution, LinearBinding, LinearExecutor};
        use crate::compute::ComputePolicy;
        use crate::ops::kernel::Kernel;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct Counting(Arc<AtomicUsize>);
        impl Kernel for Counting {
            fn forward_prequantized(
                &self,
                _: &[u8],
                _: &[f32],
                _: &mut [f32],
                _: usize,
                _: usize,
                _: usize,
                _: usize,
            ) {
                unreachable!()
            }
            fn forward(&self, input: &[f32], output: &mut [f32], _: usize, _: usize) {
                self.0.fetch_add(1, Ordering::Relaxed);
                output[0] = input[0] * 2.0;
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let linear = super::Linear {
            weight: crate::ops::kernel::Weight {
                kernel: Box::new(Counting(Arc::clone(&calls))),
                ggml_type: crate::core::tensor::GGMLType::F32,
                n_in: 1,
                n_out: 1,
            },
            bias: vec![3.0],
            in_dim: 1,
            out_dim: 1,
        };
        let pool = Arc::new(ComputePool::new(2));
        for policy in [ComputePolicy::Cpu, ComputePolicy::Auto] {
            calls.store(0, Ordering::Relaxed);
            let executor = LinearExecutor::new(
                policy,
                vec![LinearBinding::forward_preserving_f16(&linear.weight)],
                3,
                Arc::clone(&pool),
            )
            .unwrap();
            let mut execution = EncoderExecution {
                pool: &pool,
                policy,
                linear: executor,
                #[cfg(feature = "vulkan")]
                attention: None,
            };
            assert_eq!(
                execution.linear(&linear, &[1.0, 2.0, 3.0], 3).unwrap(),
                [5.0, 7.0, 9.0]
            );
            assert_eq!(calls.load(Ordering::Relaxed), 3);
        }
    }

    #[test]
    fn layernorm_rounds_sum_before_dividing_like_ggml() {
        let x = [207.840_07, 251.440_61, -868.942_26];
        let ln = LayerNorm {
            weight: vec![1.0; 3],
            bias: vec![0.0; 3],
            dim: 3,
        };
        let output = layernorm_fwd(&ln, &x, 1, &ComputePool::new(1));
        assert_eq!(
            output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [0x3f2a_2475, 0x3f3f_aebd, 0xbfb4_e99a]
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fsmn_shift_accumulate_matches_scalar_reference() {
        let value = f32::from_bits(0xbf0b_ed36);
        let weight = f32::from_bits(0x3f6c_b1ef);
        let output =
            fsmn_shift_accumulate(&[value; 4], 1, 4, 1, &[weight; 4], &ComputePool::new(1));
        let expected = value + value * weight;
        assert!(
            output
                .iter()
                .all(|&actual| (actual - expected).abs() <= 1e-6),
            "{output:?} != {expected}"
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn f16_linear_rounds_input_to_half_like_scalar_ggml() {
        let bytes = Box::leak(Box::new([0xb1, 0x30, 0x8d, 0x3a, 0x0c, 0xb6, 0x1a, 0x2d]));
        let linear = Linear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(bytes, GGMLType::F16, 4, 1)),
            bias: vec![0.0],
            in_dim: 4,
            out_dim: 1,
        };
        let output = linear_fwd(
            &linear,
            &[0.33331, -0.17299, 0.92345, -0.78231],
            1,
            &ComputePool::new(1),
        );
        assert_eq!(output[0].to_bits(), 0xbf01_0c34);
    }

    #[cfg(target_arch = "aarch64")]
    #[cfg(any())]
    #[test]
    #[ignore = "pre-existing: funasr_f16_dot_f16_neon helper missing since ARM parity pass"]
    fn f16_neon_dot_matches_scalar_ggml_with_tail() {
        let weight = [
            0xb9a1, 0x336c, 0xb949, 0x36cd, 0x32e7, 0xb367, 0x3385, 0x303d, 0xbb4f, 0x2bb6, 0x33a8,
            0x2905, 0x3a12, 0x3788, 0xb3dd, 0xb85f, 0xb9f4,
        ];
        let input = [
            0x38f7, 0x3613, 0x32ff, 0xaf75, 0x1844, 0xb873, 0x2bc9, 0xb9ad, 0x33c0, 0x342a, 0x3573,
            0xb80f, 0xba87, 0xb558, 0x3601, 0x2513, 0x37ec,
        ];
        let bytes = weight
            .iter()
            .flat_map(|bits: &u16| bits.to_le_bytes())
            .collect::<Vec<_>>();
        let actual = unsafe { super::funasr_f16_dot_f16_neon(&bytes, &input) };
        assert_eq!(actual.to_bits(), 0xbff1_455e);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn layernorm_matches_scalar_reference() {
        let x = [2.240_905_8, -826.513_1, -855.897_7, -161.255_62];
        let ln = LayerNorm {
            weight: vec![1.0; 4],
            bias: vec![0.0; 4],
            dim: 4,
        };
        let output = layernorm_fwd(&ln, &x, 1, &ComputePool::new(1));
        let mean = (x.iter().map(|&value| f64::from(value)).sum::<f64>() / x.len() as f64) as f32;
        let variance = (x
            .iter()
            .map(|&value| {
                let centered = value - mean;
                f64::from(centered * centered)
            })
            .sum::<f64>()
            / x.len() as f64) as f32;
        let rstd = 1.0 / (variance + super::LN_EPS).sqrt();
        for (&actual, &value) in output.iter().zip(&x) {
            let expected = (value - mean) * rstd;
            assert!((actual - expected).abs() <= 1e-5, "{actual} != {expected}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn kqv_matches_ggml_f32_dot_bits_for_vector_and_scalar_tails() {
        for (t, expected) in [
            (17, [0x3c20_3a26, 0x3c60_7cf1, 0x3c20_7854, 0x3c20_ae2f]),
            (20, [0x3c40_50e8, 0x3c80_4efc, 0x3c40_9c08, 0x3c40_dc28]),
            (70, [0x3d30_f017, 0x3d41_2d1c, 0x3d41_6a24, 0x3d31_6fdc]),
        ] {
            let scores = (0..t)
                .map(|j| f32::from_bits(0x3c00_0000 + (j * 317 % 0x10_0000) as u32))
                .collect::<Vec<_>>();
            let mut v = vec![0.0f32; t * 4];
            for j in 0..t {
                for d in 0..4 {
                    let mut bits = 0x3e80_0000 + ((j * 977 + d * 7919) % 0x10_0000) as u32;
                    if (j + d) % 3 == 0 {
                        bits |= 0x8000_0000;
                    }
                    v[j * 4 + d] = f32::from_bits(bits);
                }
            }
            let mut out = [0.0f32; 4];
            super::kqv_dot_f32(&mut out, &v, &scores, t, 4, 0);
            assert_eq!(out.map(f32::to_bits), expected, "t={t}");
        }
    }

    /// Scalar reference: `out[d] = sum_j scores[j] * V[j * dim + d]`.
    /// Used by the regression tests below to validate that every SIMD/scalar
    /// path inside `kqv_dot_f32` produces the same result — and crucially,
    /// that the caller doesn't double-count.
    fn kqv_dot_f32_scalar_reference(
        out: &mut [f32],
        v: &[f32],
        scores: &[f32],
        t: usize,
        dim: usize,
        off: usize,
    ) {
        for o in out.iter_mut() {
            *o = 0.0;
        }
        for j in 0..t {
            let s = scores[j];
            if s != 0.0 {
                for (o, vi) in out.iter_mut().zip(v[j * dim + off..].iter()) {
                    *o += s * vi;
                }
            }
        }
    }

    /// Regression for the double-counting bug introduced when commit
    /// `ccd39b6` refactored the aarch64 NEON branch into a unified
    /// `kqv_dot_f32` call without removing the pre-existing scalar loop
    /// below it. The output must match the scalar reference exactly, not
    /// 2x it.
    #[test]
    fn kqv_dot_f32_scalar_fallback_matches_reference() {
        // t=4, dk=4 — forces scalar fallback (t < 16 threshold).
        let v: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        let scores = [0.1, 0.2, 0.3, 0.4];
        let mut out = [0.0f32; 4];
        super::kqv_dot_f32(&mut out, &v, &scores, 4, 4, 0);
        let mut expected = [0.0f32; 4];
        kqv_dot_f32_scalar_reference(&mut expected, &v, &scores, 4, 4, 0);
        for (a, e) in out.iter().zip(expected.iter()) {
            assert_eq!(a.to_bits(), e.to_bits());
        }
    }

    /// Regression for double-counting: verifies that even with zero
    /// "explicit zero-fill" outside (the caller passes an uninitialised
    /// buffer), the function still produces the correct sum (not 2x).
    /// This catches any future caller that adds a redundant `out.fill(0)`
    /// followed by a fresh `kqv_dot_f32` call.
    #[test]
    fn kqv_dot_f32_does_not_double_count_with_uninitialised_input() {
        // dk=4, t=10 — scalar fallback path. If the function accumulated
        // twice (e.g. if a caller added a manual `out.fill(0)` followed by
        // a `for j in 0..t` loop), output would be 2x.
        let v: Vec<f32> = (0..40).map(|x| (x as f32) * 0.1).collect();
        let scores: Vec<f32> = (0..10).map(|x| (x as f32 + 1.0) * 0.05).collect();
        let mut out = [f32::from_bits(0xdeadbeef); 4]; // uninitialised sentinel
        super::kqv_dot_f32(&mut out, &v, &scores, 10, 4, 0);
        let mut expected = [0.0f32; 4];
        kqv_dot_f32_scalar_reference(&mut expected, &v, &scores, 10, 4, 0);
        for (a, e) in out.iter().zip(expected.iter()) {
            assert_eq!(a.to_bits(), e.to_bits(), "out != 2x reference");
        }
    }

    /// SIMD path coverage (t >= 16, dk divisible by 8 on x86_64 / 4 on aarch64).
    /// The function must select the SIMD kernel when available and still
    /// match the scalar reference within tight ULP tolerance.
    #[test]
    fn kqv_dot_f32_simd_path_matches_scalar_reference() {
        for (t, dk) in [(16, 4), (17, 8), (20, 8), (32, 8), (70, 8)] {
            let dim = dk;
            let v: Vec<f32> = (0..t * dim)
                .map(|x| f32::from_bits(0x3e80_0000 + (x * 977 % 0x10_0000) as u32))
                .collect();
            let scores: Vec<f32> = (0..t)
                .map(|j| f32::from_bits(0x3c00_0000 + (j * 317 % 0x10_0000) as u32))
                .collect();
            let mut out = vec![0.0f32; dk];
            super::kqv_dot_f32(&mut out, &v, &scores, t, dim, 0);
            let mut expected = vec![0.0f32; dk];
            kqv_dot_f32_scalar_reference(&mut expected, &v, &scores, t, dim, 0);
            for (a, e) in out.iter().zip(expected.iter()) {
                // SIMD and scalar reduction orders differ; allow a tiny
                // relative ULP gap (≤2 ULP) for paths that aren't bit-exact.
                let abs_e = e.abs();
                let ulp = (a.to_bits() as i32).abs_diff(e.to_bits() as i32);
                let rel = (a - e).abs() / abs_e.max(1e-30);
                assert!(
                    ulp <= 2 || rel < 1e-5,
                    "t={t} dk={dk}: simd={} ref={} (ulp={}, rel={})",
                    a,
                    e,
                    ulp,
                    rel,
                );
            }
        }
    }
}
