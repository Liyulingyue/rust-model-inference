//! Weight loading for the released FLUNG-8B safetensors checkpoint.
//!
//! Every projection keeps a borrowed view of the mmap. The embedding table is
//! the exception in access pattern (one row at a time), but it is still read
//! from the same mapping and never copied wholesale.

use super::config::FlungConfig;
use crate::core::tensor::{MetaValue, TensorSource};
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::nn::Linear;
use crate::ops::{bf16_round_inplace, sum_sq_f32};

pub(super) struct EmbedTable<'a> {
    weight: Weight<'a>,
    vocab: usize,
    dim: usize,
}

impl<'a> EmbedTable<'a> {
    fn load(source: &'a dyn TensorSource, config: &FlungConfig) -> Result<Self, String> {
        let name = "embed_table.weight";
        let info = source
            .tensor_info(name)
            .ok_or_else(|| format!("Missing tensor: {name}"))?;
        let expected = [config.d_model as u64, config.vocab_size as u64];
        if info.dims != expected {
            return Err(format!(
                "Invalid {name}: shape {:?}; expected {expected:?}",
                info.dims
            ));
        }
        let bytes = source
            .tensor_slice(name)
            .ok_or_else(|| format!("Missing tensor data: {name}"))?;
        let expected_bytes = info
            .checked_nbytes()
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| format!("Invalid {name} byte size"))?;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "Invalid {name} data length: {}; expected {expected_bytes}",
                bytes.len()
            ));
        }
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            bytes,
            info.ggml_type,
            config.d_model,
            config.vocab_size,
        ));
        if !weight.supports_embedding_lookup() {
            return Err(format!(
                "Unsupported {name} type {:?} for embedding lookup",
                info.ggml_type
            ));
        }
        Ok(Self {
            weight,
            vocab: config.vocab_size,
            dim: config.d_model,
        })
    }

    fn read_row(&self, token: u32, output: &mut [f32]) -> Result<(), String> {
        let token = token as usize;
        if token >= self.vocab || output.len() != self.dim {
            return Err(format!(
                "Invalid FLUNG token {token} or embedding row width"
            ));
        }
        self.weight.embedding_lookup(token as u32, output);
        Ok(())
    }

    /// `F.normalize(embed_table.weight[token])`, rounded to BF16 like the
    /// official BF16 embedding path. `embed_scale` is applied by the caller
    /// because the sampler's expected-state path scales after the matmul.
    pub(super) fn normalized_row(&self, token: u32, output: &mut [f32]) -> Result<(), String> {
        self.read_row(token, output)?;
        let sum_sq = sum_sq_f32(output);
        let norm = (sum_sq as f32).sqrt().max(1.0e-12);
        let inverse = 1.0 / norm;
        for value in output.iter_mut() {
            *value *= inverse;
        }
        bf16_round_inplace(output);
        Ok(())
    }

    pub(super) fn token_state(
        &self,
        token: u32,
        scale: f32,
        output: &mut [f32],
    ) -> Result<(), String> {
        self.normalized_row(token, output)?;
        for value in output.iter_mut() {
            *value *= scale;
        }
        bf16_round_inplace(output);
        Ok(())
    }
}

pub(super) struct Block<'a> {
    pub(super) qkv: Linear<'a>,
    pub(super) proj: Linear<'a>,
    pub(super) mlp_gate_up: Linear<'a>,
    pub(super) mlp_down: Linear<'a>,
    pub(super) mod1: Linear<'a>,
    pub(super) mod2: Linear<'a>,
    pub(super) query_norm: Vec<f32>,
    pub(super) key_norm: Vec<f32>,
}

pub(super) struct FlungWeights<'a> {
    pub(super) embed: EmbedTable<'a>,
    pub(super) self_cond: Linear<'a>,
    pub(super) time_in: Linear<'a>,
    pub(super) time_out: Linear<'a>,
    pub(super) ref_time_in: Linear<'a>,
    pub(super) ref_time_out: Linear<'a>,
    pub(super) blocks: Vec<Block<'a>>,
    pub(super) output_head: Linear<'a>,
    pub(super) flow_velocity: Option<Linear<'a>>,
    pub(super) ones: Vec<f32>,
}

impl<'a> FlungWeights<'a> {
    pub(super) fn load(source: &'a dyn TensorSource, config: &FlungConfig) -> Result<Self, String> {
        let d = config.d_model;
        let mlp_hidden = config.mlp_hidden();
        let head_dim = config.head_dim();
        let embed = EmbedTable::load(source, config)?;
        let self_cond = linear(source, "self_cond_proj", d * 2, d, true)?;
        let time_in = linear(
            source,
            "time_embed.mlp.in_layer",
            config.time_embed_dim,
            d,
            true,
        )?;
        let time_out = linear(source, "time_embed.mlp.out_layer", d, d, true)?;
        let ref_time_in = linear(
            source,
            "ref_time_embed.mlp.in_layer",
            config.time_embed_dim,
            d,
            true,
        )?;
        let ref_time_out = linear(source, "ref_time_embed.mlp.out_layer", d, d, true)?;
        let output_head = linear(source, "output_head.proj", d, config.vocab_size, true)?;
        let flow_velocity = load_flow_head(source, d)?;
        let mut blocks = Vec::with_capacity(config.depth);
        for index in 0..config.depth {
            blocks.push(load_block(
                source,
                index,
                d,
                mlp_hidden,
                head_dim,
                config.linear_bias,
            )?);
        }
        Ok(Self {
            embed,
            self_cond,
            time_in,
            time_out,
            ref_time_in,
            ref_time_out,
            blocks,
            output_head,
            flow_velocity,
            ones: vec![1.0; d],
        })
    }
}

fn load_block<'a>(
    source: &'a dyn TensorSource,
    index: usize,
    d: usize,
    mlp_hidden: usize,
    head_dim: usize,
    linear_bias: bool,
) -> Result<Block<'a>, String> {
    let prefix = format!("blocks.{index}");
    let qkv = linear(source, &format!("{prefix}.attn.qkv"), d, 3 * d, linear_bias)?;
    let proj = linear(source, &format!("{prefix}.attn.proj"), d, d, linear_bias)?;
    let mlp_gate_up = linear(
        source,
        &format!("{prefix}.mlp.0"),
        d,
        2 * mlp_hidden,
        linear_bias,
    )?;
    let mlp_down = linear(
        source,
        &format!("{prefix}.mlp.2"),
        mlp_hidden,
        d,
        linear_bias,
    )?;
    let mod1 = linear(source, &format!("{prefix}.mod1.lin"), d, 3 * d, false)?;
    let mod2 = linear(source, &format!("{prefix}.mod2.lin"), d, 3 * d, false)?;
    let query_norm = floats(
        source,
        &format!("{prefix}.attn.norm.query_norm.scale"),
        head_dim,
    )?;
    let key_norm = floats(
        source,
        &format!("{prefix}.attn.norm.key_norm.scale"),
        head_dim,
    )?;
    Ok(Block {
        qkv,
        proj,
        mlp_gate_up,
        mlp_down,
        mod1,
        mod2,
        query_norm,
        key_norm,
    })
}

fn load_flow_head<'a>(
    source: &'a dyn TensorSource,
    d: usize,
) -> Result<Option<Linear<'a>>, String> {
    if source
        .metadata("flung.flow_velocity_zero")
        .is_some_and(|value| matches!(value, MetaValue::Bool(true)))
    {
        return Ok(None);
    }
    let name = "flow_velocity_head.weight";
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if info.dims != [d as u64, d as u64] {
        return Err(format!(
            "Invalid {name}: shape {:?}; expected {:?}",
            info.dims,
            [d, d]
        ));
    }
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor data: {name}"))?;
    let bias = floats(source, "flow_velocity_head.bias", d)?;
    // The released 8B checkpoint initialises this head to zero. The residual
    // term then contributes exactly nothing, so skipping the D x D projection
    // is both faithful and removes one large projection per denoising step.
    if bytes.iter().all(|byte| *byte == 0) && bias.iter().all(|value| *value == 0.0) {
        return Ok(None);
    }
    Ok(Some(linear(source, "flow_velocity_head", d, d, true)?))
}

fn linear<'a>(
    source: &'a dyn TensorSource,
    prefix: &str,
    n_in: usize,
    n_out: usize,
    bias: bool,
) -> Result<Linear<'a>, String> {
    let weight = format!("{prefix}.weight");
    let bias = bias.then(|| format!("{prefix}.bias"));
    Linear::from_source(source, &weight, bias.as_deref(), n_in, n_out)
        .map_err(|error| format!("Load {prefix}: {error}"))
}

fn floats(source: &dyn TensorSource, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let values = crate::ops::nn::load_float_values(source, name, &[len as u64])
        .map_err(|error| format!("Load {name}: {error}"))?;
    if values.len() != len || values.iter().any(|value| !value.is_finite()) {
        return Err(format!("Invalid or non-finite {name}"));
    }
    Ok(values)
}
