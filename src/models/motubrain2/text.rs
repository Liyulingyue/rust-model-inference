//! The frozen T5Gemma instruction encoder used by Motubrain Base.

use super::execution::Execution;
use crate::compute::linear::LinearExecutor;
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::format::safetensors::SafetensorSource;
use crate::ops::nn::{
    attention_on_cpu_with_math, load_float_values, AttentionMath, AttentionSpec, Linear,
};
use crate::ops::rope::neox::rope_neox_apply_coefficients;
use crate::ops::{gelu_mul_inplace, rms_norm_inplace, vec_add_into, vec_scale_f32};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Component, Path};
use std::sync::Arc;
use tokenizers::{PostProcessor, Tokenizer, TruncationParams};

const MAX_TOKENS: usize = super::config::MAX_TOKENS;
const LINEAR_TILE: usize = 64;
const ENCODER_PREFIX: &str = "encoder.";
const FULL_PREFIX: &str = "model.encoder.";

#[derive(Deserialize)]
struct ComponentConfig {
    model_type: String,
    encoder: EncoderConfig,
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum LayerKind {
    SlidingAttention,
    FullAttention,
}

#[derive(Deserialize)]
struct EncoderConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    hidden_activation: String,
    rms_norm_eps: f32,
    rope_theta: f32,
    sliding_window: usize,
    layer_types: Vec<LayerKind>,
    query_pre_attn_scalar: f32,
    attn_logit_softcapping: f32,
    #[serde(default)]
    is_decoder: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
}

impl EncoderConfig {
    fn load(path: &Path) -> Result<Self, String> {
        let config: ComponentConfig = read_json(path, 128 * 1024)?;
        let encoder = config.encoder;
        if config.model_type != "t5gemma"
            || encoder.model_type != "t5_gemma_module"
            || encoder.is_decoder
        {
            return Err("Motubrain needs a T5Gemma encoder configuration".into());
        }
        if encoder.rope_scaling.is_some() || encoder.rope_parameters.is_some() {
            return Err("Motubrain T5Gemma requires the default unscaled RoPE".into());
        }
        if encoder.attention_bias || encoder.hidden_activation != "gelu_pytorch_tanh" {
            return Err("Motubrain T5Gemma requires bias-free attention and tanh GeGLU".into());
        }
        if !(1..=4096).contains(&encoder.hidden_size)
            || !(1..=16384).contains(&encoder.intermediate_size)
            || !(1..=64).contains(&encoder.num_hidden_layers)
            || !(1..=64).contains(&encoder.num_attention_heads)
            || encoder.num_key_value_heads == 0
            || !encoder
                .num_attention_heads
                .is_multiple_of(encoder.num_key_value_heads)
            || !(2..=256).contains(&encoder.head_dim)
            || !encoder.head_dim.is_multiple_of(2)
            || encoder.query_width() > 4096
            || !(1..=262144).contains(&encoder.vocab_size)
            || encoder.max_position_embeddings == 0
            || encoder.sliding_window == 0
            || encoder.layer_types.len() != encoder.num_hidden_layers
        {
            return Err("Invalid Motubrain T5Gemma encoder dimensions or layer pattern".into());
        }
        let positive = [
            encoder.rms_norm_eps,
            encoder.rope_theta,
            encoder.query_pre_attn_scalar,
            encoder.attn_logit_softcapping,
        ];
        if positive
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("Invalid Motubrain T5Gemma normalization or attention parameters".into());
        }
        Ok(encoder)
    }

    fn token_limit(&self) -> usize {
        self.max_position_embeddings.min(MAX_TOKENS)
    }

    fn query_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    fn attention(&self, query_tokens: usize, key_tokens: usize) -> AttentionSpec {
        AttentionSpec {
            query_tokens,
            key_tokens,
            query_heads: self.num_attention_heads,
            key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            causal: false,
            scale: self.query_pre_attn_scalar.sqrt().recip(),
        }
    }

    fn tensor_count(&self) -> usize {
        // Token embedding, final RMS norm, and seven projections plus four norms per layer.
        2 + 11 * self.num_hidden_layers
    }
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path, limit: usize) -> Result<T, String> {
    let mut data = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(limit as u64 + 1).read_to_end(&mut data))
        .map_err(|err| format!("Read {}: {err}", path.display()))?;
    if data.len() > limit {
        return Err(format!("{} exceeds {limit} bytes", path.display()));
    }
    serde_json::from_slice(&data).map_err(|err| format!("Parse {}: {err}", path.display()))
}

#[derive(Deserialize)]
struct SafetensorIndex {
    weight_map: BTreeMap<String, String>,
}

struct EncoderShards {
    files: Vec<SafetensorSource>,
    entries: HashMap<String, usize>,
}

impl TensorSource for EncoderShards {
    fn metadata(&self, _key: &str) -> Option<&MetaValue> {
        None
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.files[*self.entries.get(name)?].tensor_info(name)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.files[*self.entries.get(name)?].tensor_slice(name)
    }
}

fn open_weights(
    directory: &Path,
    count: usize,
) -> Result<(Box<dyn TensorSource>, &'static str), String> {
    let single = directory.join("model.safetensors");
    if single.is_file() {
        let weights = SafetensorSource::open(&[single])?;
        if weights.len() != count {
            return Err(format!(
                "T5Gemma encoder expects {count} tensors in model.safetensors"
            ));
        }
        let prefix = if weights
            .tensor_info("model.encoder.embed_tokens.weight")
            .is_some()
        {
            FULL_PREFIX
        } else {
            ENCODER_PREFIX
        };
        return Ok((Box::new(weights), prefix));
    }
    let index: SafetensorIndex = read_json(
        &directory.join("model.safetensors.index.json"),
        4 * 1024 * 1024,
    )?;
    let prefix = if index
        .weight_map
        .contains_key("model.encoder.embed_tokens.weight")
    {
        FULL_PREFIX
    } else {
        ENCODER_PREFIX
    };
    let mut names_by_file: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for (name, file) in &index.weight_map {
        if name.starts_with(prefix) {
            let path = Path::new(file);
            if path.extension().and_then(|ext| ext.to_str()) != Some("safetensors")
                || path
                    .components()
                    .any(|part| !matches!(part, Component::Normal(_)))
            {
                return Err(format!("Invalid local T5Gemma safetensors shard: {file:?}"));
            }
            names_by_file.entry(file).or_default().push(name.clone());
        }
    }
    if names_by_file.values().map(Vec::len).sum::<usize>() != count {
        return Err(format!("T5Gemma index expects {count} encoder tensors"));
    }
    let mut shards = EncoderShards {
        files: Vec::with_capacity(names_by_file.len()),
        entries: HashMap::with_capacity(count),
    };
    for (file, names) in names_by_file {
        let source = SafetensorSource::open(&[directory.join(file)])?;
        for name in names {
            if source.tensor_info(&name).is_none() {
                return Err(format!(
                    "T5Gemma index tensor {name} is missing from shard {file}"
                ));
            }
            shards.entries.insert(name, shards.files.len());
        }
        shards.files.push(source);
    }
    Ok((Box::new(shards), prefix))
}

struct Layer<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    output: Linear<'a>,
    gate: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
    pre_attention: Vec<f32>,
    post_attention: Vec<f32>,
    pre_ffn: Vec<f32>,
    post_ffn: Vec<f32>,
}

impl<'a> Layer<'a> {
    fn load(
        source: &'a dyn TensorSource,
        config: &EncoderConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let width = config.hidden_size;
        let ffn = config.intermediate_size;
        let matrix = |name: &str, n_in, n_out| {
            load_linear(source, &format!("{prefix}.{name}.weight"), n_in, n_out)
        };
        let norm = |name: &str| load_norm(source, &format!("{prefix}.{name}.weight"), width);
        Ok(Self {
            q: matrix("self_attn.q_proj", width, config.query_width())?,
            k: matrix("self_attn.k_proj", width, config.kv_width())?,
            v: matrix("self_attn.v_proj", width, config.kv_width())?,
            output: matrix("self_attn.o_proj", config.query_width(), width)?,
            gate: matrix("mlp.gate_proj", width, ffn)?,
            up: matrix("mlp.up_proj", width, ffn)?,
            down: matrix("mlp.down_proj", ffn, width)?,
            pre_attention: norm("pre_self_attn_layernorm")?,
            post_attention: norm("post_self_attn_layernorm")?,
            pre_ffn: norm("pre_feedforward_layernorm")?,
            post_ffn: norm("post_feedforward_layernorm")?,
        })
    }

    fn projections(&self) -> [&Linear<'a>; 7] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.output,
            &self.gate,
            &self.up,
            &self.down,
        ]
    }
}

#[derive(yoke::Yokeable)]
struct TextWeights<'a> {
    embedding: Linear<'a>,
    layers: Vec<Layer<'a>>,
    norm: Vec<f32>,
}

impl<'a> TextWeights<'a> {
    fn load(
        source: &'a dyn TensorSource,
        config: &EncoderConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let embedding = load_linear(
            source,
            &format!("{prefix}embed_tokens.weight"),
            config.hidden_size,
            config.vocab_size,
        )?;
        let layers = (0..config.num_hidden_layers)
            .map(|layer| Layer::load(source, config, &format!("{prefix}layers.{layer}")))
            .collect::<Result<_, _>>()?;
        let norm = load_norm(source, &format!("{prefix}norm.weight"), config.hidden_size)?;
        Ok(Self {
            embedding,
            layers,
            norm,
        })
    }
}

fn load_linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    n_in: usize,
    n_out: usize,
) -> Result<Linear<'a>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing T5Gemma tensor: {name}"))?;
    if !matches!(
        info.ggml_type,
        GGMLType::BF16 | GGMLType::F16 | GGMLType::F32 | GGMLType::Q8_0
    ) {
        return Err(format!(
            "Unsupported T5Gemma storage {:?} for {name}",
            info.ggml_type
        ));
    }
    Ok(Linear::from_source(source, name, None, n_in, n_out)?.with_f32_activations())
}

fn load_norm(source: &dyn TensorSource, name: &str, width: usize) -> Result<Vec<f32>, String> {
    let mut weights = load_float_values(source, name, &[width as u64])?;
    // T5Gemma stores an offset from the unit RMS multiplier.
    weights.iter_mut().for_each(|value| *value += 1.0);
    if weights.iter().any(|value| !value.is_finite()) {
        return Err(format!("Non-finite T5Gemma norm tensor {name}"));
    }
    Ok(weights)
}

fn tokenizer(path: &Path, config: &EncoderConfig) -> Result<Tokenizer, String> {
    let size = std::fs::metadata(path)
        .map_err(|err| format!("Read {}: {err}", path.display()))?
        .len();
    if size > 64 * 1024 * 1024 {
        return Err(format!(
            "T5Gemma tokenizer is oversized: {}",
            path.display()
        ));
    }
    let mut tokenizer =
        Tokenizer::from_file(path).map_err(|err| format!("Load {}: {err}", path.display()))?;
    if tokenizer.get_vocab_size(true) != config.vocab_size {
        return Err("T5Gemma tokenizer vocabulary size differs from the encoder".into());
    }
    let max_length = config.token_limit();
    if tokenizer
        .get_post_processor()
        .is_some_and(|post| post.added_tokens(false) >= max_length)
    {
        return Err("T5Gemma tokenizer adds too many special tokens".into());
    }
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length,
            ..Default::default()
        }))
        .map_err(|err| format!("Configure T5Gemma tokenizer: {err}"))?;
    Ok(tokenizer)
}

/// Local T5Gemma encoder. `encode` takes the rendered Motubrain instruction.
pub struct TextEncoder {
    config: EncoderConfig,
    tokenizer: Tokenizer,
    weights: yoke::Yoke<TextWeights<'static>, Box<dyn TensorSource>>,
    pool: Arc<ComputePool>,
    attention_pool: rayon::ThreadPool,
    policy: ComputePolicy,
    convrot_group: Option<usize>,
}

impl TextEncoder {
    pub fn open(
        source: &Path,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        validate_backend(policy)?;
        let config = EncoderConfig::load(&source.join("config.json"))?;
        let tokenizer = tokenizer(&source.join("tokenizer.json"), &config)?;
        let (weights, prefix) = open_weights(source, config.tensor_count())?;
        let weights = yoke::Yoke::try_attach_to_cart(weights, |source| {
            TextWeights::load(source, &config, prefix)
        })?;
        let attention_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(pool.n_threads())
            .build()
            .map_err(|err| format!("T5Gemma CPU attention pool: {err}"))?;
        Ok(Self {
            config,
            tokenizer,
            weights,
            pool,
            attention_pool,
            policy,
            convrot_group: None,
        })
    }

    /// Build a T5Gemma encoder from a source whose logical `.weight` tensors
    /// already follow the encoder's Q8/F32 storage contract.
    ///
    /// Vidu-S3 uses the same T5Gemma encoder graph with EntroPack's convrot
    /// rotation.  Its source exposes the rotated codes as Q8_0; rotating the
    /// activation here restores the original basis without a second weight
    /// quantization.
    pub(crate) fn from_source(
        source: Box<dyn TensorSource>,
        config_path: &Path,
        tokenizer_path: &Path,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
        convrot_group: Option<usize>,
    ) -> Result<Self, String> {
        validate_backend(policy)?;
        let config = EncoderConfig::load(config_path)?;
        if let Some(group) = convrot_group {
            if !crate::ops::convrot::is_group(group)
                || !config.hidden_size.is_multiple_of(group)
                || !config.query_width().is_multiple_of(group)
                || !config.kv_width().is_multiple_of(group)
                || !config.intermediate_size.is_multiple_of(group)
            {
                return Err("T5Gemma convrot group does not divide its projections".into());
            }
        }
        let tokenizer = tokenizer(tokenizer_path, &config)?;
        let prefix = if source
            .tensor_info("model.encoder.embed_tokens.weight")
            .is_some()
        {
            FULL_PREFIX
        } else {
            ENCODER_PREFIX
        };
        let weights = yoke::Yoke::try_attach_to_cart(source, |source| {
            TextWeights::load(source, &config, prefix)
        })?;
        let attention_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(pool.n_threads())
            .build()
            .map_err(|err| format!("T5Gemma CPU attention pool: {err}"))?;
        Ok(Self {
            config,
            tokenizer,
            weights,
            pool,
            attention_pool,
            policy,
            convrot_group,
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    pub fn tokenize(&self, prompt: &str) -> Result<Vec<u32>, String> {
        let encoding = self
            .tokenizer
            .encode_fast(prompt, true)
            .map_err(|err| format!("T5Gemma tokenize: {err}"))?;
        let ids = encoding.get_ids();
        if ids.len() > self.config.token_limit()
            || ids.iter().any(|id| *id as usize >= self.config.vocab_size)
        {
            return Err("T5Gemma tokenizer produced IDs outside the encoder contract".into());
        }
        Ok(ids.to_vec())
    }

    pub fn encode(&self, prompt: &str) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let ids = self.tokenize(prompt)?;
        let rows = ids.len();
        if rows == 0 {
            return Err("T5Gemma needs at least one instruction token".into());
        }
        validate_backend(self.policy)?;

        let config = &self.config;
        if self.policy == ComputePolicy::Vulkan
            && config.sliding_window < rows
            && config.layer_types.contains(&LayerKind::SlidingAttention)
        {
            return Err("T5Gemma Vulkan does not support a masked sliding window".into());
        }
        let mut execution = Execution::new_with_widths(
            self.policy,
            self.pool.clone(),
            &self.attention_pool,
            (config.query_width(), config.kv_width()),
            rows,
            rows,
        )
        .map_err(|err| err.to_string())?;
        execution.attention_math = Some(AttentionMath::Softcap(config.attn_logit_softcapping));
        let width = config.hidden_size;
        let weights = self.weights.get();
        let mut hidden = vec![0.0; rows * width];
        for (&id, row) in ids.iter().zip(hidden.chunks_exact_mut(width)) {
            weights.embedding.embedding_lookup(id, row)?;
        }
        vec_scale_f32(&mut hidden, (width as f32).sqrt());
        super::trace("motubrain2.text.embedding", None, width, &hidden);

        let rope = Rotary::new(config, rows);
        let mut device_linears = 0;
        let mut input = hidden.clone();
        for (index, layer) in weights.layers.iter().enumerate() {
            let mut projections =
                projection_executor(self.policy, layer.projections(), rows, self.pool.clone())?;
            input.copy_from_slice(&hidden);
            rms_rows(&mut input, &layer.pre_attention, config.rms_norm_eps);
            if let Some(group) = self.convrot_group {
                crate::ops::convrot::transform_rows(&mut input, rows, config.hidden_size, group)?;
            }
            let [mut query, mut key, value] = project(
                &mut projections,
                [&layer.q, &layer.k, &layer.v],
                &input,
                rows,
                &mut device_linears,
            )?;
            rope.apply(&mut query, config.query_width());
            rope.apply(&mut key, config.kv_width());
            let window = match config.layer_types[index] {
                LayerKind::SlidingAttention => config.sliding_window,
                LayerKind::FullAttention => rows,
            };
            let attended = if window >= rows {
                execution.attend(&query, &key, &value, config.attention(rows, rows))?
            } else {
                self.attend_windowed(&query, &key, &value, rows, window)?
            };
            let mut attended = attended;
            if let Some(group) = self.convrot_group {
                crate::ops::convrot::transform_rows(
                    &mut attended,
                    rows,
                    config.query_width(),
                    group,
                )?;
            }
            let [mut output] = project(
                &mut projections,
                [&layer.output],
                &attended,
                rows,
                &mut device_linears,
            )?;
            rms_rows(&mut output, &layer.post_attention, config.rms_norm_eps);
            vec_add_into(&output, &mut hidden);

            input.copy_from_slice(&hidden);
            rms_rows(&mut input, &layer.pre_ffn, config.rms_norm_eps);
            if let Some(group) = self.convrot_group {
                crate::ops::convrot::transform_rows(&mut input, rows, config.hidden_size, group)?;
            }
            let [gate, mut up] = project(
                &mut projections,
                [&layer.gate, &layer.up],
                &input,
                rows,
                &mut device_linears,
            )?;
            gelu_mul_inplace(&gate, &mut up);
            if let Some(group) = self.convrot_group {
                crate::ops::convrot::transform_rows(
                    &mut up,
                    rows,
                    config.intermediate_size,
                    group,
                )?;
            }
            let [mut down] = project(
                &mut projections,
                [&layer.down],
                &up,
                rows,
                &mut device_linears,
            )?;
            rms_rows(&mut down, &layer.post_ffn, config.rms_norm_eps);
            vec_add_into(&down, &mut hidden);
            super::trace("motubrain2.text.layer", Some(index), width, &hidden);
        }
        rms_rows(&mut hidden, &weights.norm, config.rms_norm_eps);
        if hidden.iter().any(|x| !x.is_finite()) {
            return Err("T5Gemma produced non-finite features".into());
        }
        super::trace("motubrain2.text.features", None, width, &hidden);
        self.policy.trace(
            "motubrain2.text",
            if device_linears + execution.device_attention > 0 {
                UsedBackend::Vulkan
            } else {
                UsedBackend::Cpu
            },
            rows,
        );
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "motubrain2.text device_linears={device_linears} device_attention={}",
                execution.device_attention
            );
        }
        Ok((
            ids,
            hidden.chunks_exact(width).map(<[f32]>::to_vec).collect(),
        ))
    }

    fn attend_windowed(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        rows: usize,
        window: usize,
    ) -> Result<Vec<f32>, String> {
        let config = &self.config;
        let query_width = config.query_width();
        let kv_width = config.kv_width();
        let math = AttentionMath::Softcap(config.attn_logit_softcapping);
        let scalar = crate::ops::scalar_mode();
        let mut output = vec![0.0; query.len()];
        self.attention_pool.install(|| {
            output
                .par_chunks_mut(query_width)
                .zip(query.par_chunks(query_width))
                .enumerate()
                .try_for_each(|(i, (out, query))| {
                    let _numerics = crate::ops::ScalarDispatchScope::new(scalar);
                    // Available on either side when |key - query| < window.
                    let start = i.saturating_sub(window - 1);
                    let end = (i + window).min(rows);
                    let range = start * kv_width..end * kv_width;
                    let attended = attention_on_cpu_with_math(
                        query,
                        &key[range.clone()],
                        &value[range],
                        config.attention(1, end - start),
                        math,
                    )?;
                    out.copy_from_slice(&attended);
                    Ok::<(), String>(())
                })
        })?;
        Ok(output)
    }
}

fn validate_backend(policy: ComputePolicy) -> Result<(), String> {
    policy.check_build()?;
    if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
        return Err("T5Gemma strict Vulkan requires RMI_SCALAR to be off".into());
    }
    #[cfg(feature = "vulkan")]
    if policy == ComputePolicy::Vulkan {
        policy
            .context()
            .map_err(|err| format!("T5Gemma Vulkan: {err}"))?;
    }
    Ok(())
}

fn rms_rows(values: &mut [f32], weight: &[f32], epsilon: f32) {
    for row in values.chunks_exact_mut(weight.len()) {
        rms_norm_inplace(row, weight, epsilon);
    }
}

struct Rotary {
    cos: Vec<f32>,
    sin: Vec<f32>,
    head_dim: usize,
}

impl Rotary {
    fn new(config: &EncoderConfig, rows: usize) -> Self {
        let head_dim = config.head_dim;
        let inverse: Vec<_> = (0..head_dim / 2)
            .map(|pair| {
                config
                    .rope_theta
                    .powf((2 * pair) as f32 / head_dim as f32)
                    .recip()
            })
            .collect();
        let mut cos = Vec::with_capacity(rows * inverse.len());
        let mut sin = Vec::with_capacity(cos.capacity());
        for position in 0..rows {
            for &frequency in &inverse {
                let (s, c) = (position as f32 * frequency).sin_cos();
                sin.push(s);
                cos.push(c);
            }
        }
        Self { cos, sin, head_dim }
    }

    fn apply(&self, values: &mut [f32], width: usize) {
        let half = self.head_dim / 2;
        let tables = self.cos.chunks_exact(half).zip(self.sin.chunks_exact(half));
        for (row, (cos, sin)) in values.chunks_exact_mut(width).zip(tables) {
            rope_neox_apply_coefficients(row, self.head_dim, cos, sin);
        }
    }
}

fn projection_executor<'model, 'weights: 'model>(
    policy: ComputePolicy,
    layers: impl IntoIterator<Item = &'model Linear<'weights>>,
    rows: usize,
    pool: Arc<ComputePool>,
) -> Result<LinearExecutor<'model, 'weights>, String> {
    let bindings = layers.into_iter().map(Linear::binding).collect();
    let executor = LinearExecutor::new(policy, bindings, rows.min(LINEAR_TILE), pool)
        .map_err(|err| format!("T5Gemma projections: {err}"))?;
    // Long serial sums lose small contributions in the released text encoder.
    #[cfg(feature = "vulkan")]
    let executor = executor.with_parallel_bf16();
    Ok(executor)
}

fn project<const N: usize>(
    executor: &mut LinearExecutor<'_, '_>,
    layers: [&Linear<'_>; N],
    input: &[f32],
    rows: usize,
    device_linears: &mut usize,
) -> Result<[Vec<f32>; N], String> {
    let mut outputs = layers.map(|layer| vec![0.0; rows * layer.n_out()]);
    let ids: Vec<_> = layers
        .iter()
        .map(|layer| executor.id_for(layer.binding().weight))
        .collect::<Result<_, _>>()
        .map_err(|err| err.to_string())?;
    let ids = std::array::from_fn(|i| ids[i]);
    let input_width = layers[0].n_in();
    let tile = executor.max_rows();
    for start in (0..rows).step_by(tile) {
        let end = (start + tile).min(rows);
        let mut index = 0;
        let slices = outputs.each_mut().map(|output| {
            let width = layers[index].n_out();
            index += 1;
            &mut output[start * width..end * width]
        });
        let used = executor
            .run_group(
                ids,
                &input[start * input_width..end * input_width],
                end - start,
                slices,
            )
            .map_err(|err| format!("T5Gemma linear: {err}"))?;
        *device_linears += used
            .iter()
            .filter(|&&backend| backend == UsedBackend::Vulkan)
            .count();
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<pad>":0,"<unk>":1,"<bos>":2,"hello":3,"你好":4,"🌙":5},"unk_token":"<unk>"}}"#;
    const PROMPT: &str = "hello   你好 🌙\thello";

    struct Fixture(PathBuf);

    impl Fixture {
        fn build() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let directory = std::env::temp_dir().join(format!(
                "rmi-motubrain-t5gemma-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&directory).unwrap();
            let fixture = Self(directory);
            fixture.json(
                "config.json",
                &json!({
                    "model_type": "t5gemma",
                    "encoder": {
                        "model_type": "t5_gemma_module",
                        "vocab_size": 6, "hidden_size": 4, "intermediate_size": 8,
                        "num_hidden_layers": 2, "num_attention_heads": 2,
                        "num_key_value_heads": 1, "head_dim": 2,
                        "max_position_embeddings": 8, "hidden_activation": "gelu_pytorch_tanh",
                        "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
                        "query_pre_attn_scalar": 2.0, "sliding_window": 2,
                        "layer_types": ["sliding_attention", "full_attention"],
                        "attention_bias": false, "attn_logit_softcapping": 0.4
                    }
                }),
            );
            std::fs::write(fixture.0.join("tokenizer.json"), TOKENIZER).unwrap();

            let mut names = vec![
                ("model.encoder.embed_tokens.weight".to_owned(), vec![6, 4]),
                ("model.encoder.norm.weight".to_owned(), vec![4]),
            ];
            for layer in 0..2 {
                for (key, shape) in [
                    ("mlp.down_proj", vec![4, 8]),
                    ("mlp.gate_proj", vec![8, 4]),
                    ("mlp.up_proj", vec![8, 4]),
                    ("post_feedforward_layernorm", vec![4]),
                    ("post_self_attn_layernorm", vec![4]),
                    ("pre_feedforward_layernorm", vec![4]),
                    ("pre_self_attn_layernorm", vec![4]),
                    ("self_attn.k_proj", vec![2, 4]),
                    ("self_attn.o_proj", vec![4, 4]),
                    ("self_attn.q_proj", vec![4, 4]),
                    ("self_attn.v_proj", vec![2, 4]),
                ] {
                    names.push((format!("model.encoder.layers.{layer}.{key}.weight"), shape));
                }
            }
            names.sort_unstable();
            let mut tensors = serde_json::Map::new();
            let mut bytes = Vec::new();
            let mut index = serde_json::Map::new();
            for (n, (key, shape)) in names.into_iter().enumerate() {
                let start = bytes.len();
                let scale = if key.ends_with("norm.weight") {
                    0.125
                } else {
                    0.03125
                };
                for i in 0..shape.iter().product::<usize>() {
                    let value = (((13 * i + 7 * n + 3 * (i / 4)) % 19) as f32 - 9.0) * scale;
                    bytes.extend(crate::ops::f32_to_bf16(value).to_le_bytes());
                }
                tensors.insert(
                    key.clone(),
                    json!({"dtype":"BF16", "shape":shape, "data_offsets":[start,bytes.len()]}),
                );
                index.insert(key, json!("encoder.safetensors"));
            }
            index.insert(
                "model.decoder.embed_tokens.weight".into(),
                json!("unused.safetensors"),
            );
            let header = serde_json::to_vec(&tensors).unwrap();
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header);
            file.extend(bytes);
            std::fs::write(fixture.0.join("encoder.safetensors"), file).unwrap();
            fixture.json("model.safetensors.index.json", &json!({"weight_map":index}));
            fixture
        }

        fn json(&self, name: &str, value: &Value) {
            std::fs::write(self.0.join(name), value.to_string()).unwrap();
        }

        fn read(&self, name: &str) -> Value {
            serde_json::from_slice(&std::fs::read(self.0.join(name)).unwrap()).unwrap()
        }

        fn open(&self) -> Result<TextEncoder, String> {
            TextEncoder::open(&self.0, Arc::new(ComputePool::new(2)), ComputePolicy::Cpu)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn text_encoder_matches_official_bf16_storage_graph() {
        let fixture = Fixture::build();
        let encoder = fixture.open().unwrap();
        let (ids, rows) = encoder.encode(PROMPT).unwrap();
        assert_eq!(ids, &[3, 4, 5, 3]);
        assert_eq!(encoder.hidden_size(), 4);
        // Transformers 4.57.6 through the pinned Motubrain wrapper, eager
        // FP32 from the same BF16 weights. Both attention patterns are active.
        let expected = [
            [1.5584421, -0.07444185, -0.7190268, 1.3001097],
            [1.335753, -0.09857672, -0.7550026, 1.5499481],
            [1.3207564, -0.09604039, -0.8308227, 1.5554644],
            [1.6009091, -0.06117723, -0.4155464, 1.296481],
        ];
        assert_eq!(rows.len(), expected.len());
        for (actual, expected) in rows.iter().zip(expected) {
            assert_eq!(actual.len(), expected.len());
            for (&a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 1e-5, "text feature {a} versus {b}");
            }
        }
    }

    #[test]
    fn text_tokenizer_keeps_literal_special_tokens_and_right_truncates() {
        let encoder = Fixture::build().open().unwrap();
        assert_eq!(encoder.tokenize("<pad> hello <bos>").unwrap(), [0, 3, 2]);
        assert_eq!(
            encoder
                .tokenize("hello hello hello hello hello hello hello 你好 🌙")
                .unwrap(),
            [3, 3, 3, 3, 3, 3, 3, 4]
        );
        assert!(encoder.encode("").is_err());
    }

    #[test]
    fn text_encoder_rejects_wrong_architecture_and_unsupported_rope() {
        let fixture = Fixture::build();
        let mut config = fixture.read("config.json");
        config["model_type"] = json!("gemma2");
        fixture.json("config.json", &config);
        assert!(fixture.open().err().unwrap().contains("T5Gemma"));
        config["model_type"] = json!("t5gemma");
        config["encoder"]["rope_scaling"] = json!({"rope_type":"linear","factor":2.0});
        fixture.json("config.json", &config);
        assert!(fixture.open().err().unwrap().contains("RoPE"));
    }

    #[test]
    fn text_encoder_rejects_missing_or_misindexed_shards() {
        let fixture = Fixture::build();
        let index_name = "model.safetensors.index.json";
        let mut index = fixture.read(index_name);
        index["weight_map"]["model.encoder.embed_tokens.weight"] = json!("missing.safetensors");
        fixture.json(index_name, &index);
        assert!(fixture
            .open()
            .err()
            .unwrap()
            .contains("missing.safetensors"));
        std::fs::write(
            fixture.0.join("missing.safetensors"),
            [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}'],
        )
        .unwrap();
        assert!(fixture.open().err().unwrap().contains("embed_tokens"));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires an accelerated Vulkan device"]
    fn text_encoder_vulkan_matches_cpu_softcap() {
        crate::ops::enable_gpu();
        let fixture = Fixture::build();
        let policy = ComputePolicy::Vulkan;
        let pool = Arc::new(ComputePool::new(2));
        let encoder = TextEncoder::open(&fixture.0, pool.clone(), policy).unwrap();
        assert!(encoder.encode(PROMPT).err().unwrap().contains("window"));

        let mut config = fixture.read("config.json");
        config["encoder"]["sliding_window"] = json!(8);
        fixture.json("config.json", &config);
        let (expected_ids, expected) = fixture.open().unwrap().encode(PROMPT).unwrap();
        let context = policy.context().unwrap().unwrap();
        let before = context.compute_stats();
        let encoder = TextEncoder::open(&fixture.0, pool, policy).unwrap();
        let (actual_ids, actual) = encoder.encode(PROMPT).unwrap();
        let stats = context.compute_stats().since(before);
        assert_eq!(actual_ids, expected_ids);
        assert_eq!(actual.len(), expected.len());
        assert!(stats.submissions >= 10, "{stats:?}");
        assert!(stats.static_uploads >= 14, "{stats:?}");
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.into_iter().zip(expected) {
                assert!((a - b).abs() < 1e-5, "text feature {a} versus {b}");
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires an accelerated Vulkan device"]
    fn text_projection_vulkan_preserves_cancellation() {
        use crate::ops::kernel::{QuantizedTensor, Weight};

        crate::ops::enable_gpu();
        let pool = Arc::new(ComputePool::new(2));
        let weight = crate::ops::f32_to_bf16(1.0).to_le_bytes().repeat(32 * 2);
        let projection = Linear::from_weight(
            Weight::from_quantized(QuantizedTensor::from_bytes(&weight, GGMLType::BF16, 32, 2)),
            None,
        )
        .unwrap();
        let mut input = std::array::from_fn::<_, 32, _>(|i| if i % 4 == 0 { 0.0 } else { 0.1 });
        input[0] = 16_777_216.0;
        input[16] = -input[0];
        // Both weight rows are all ones. Measure the surviving signal against
        // a wider sum, independently of the host's SIMD reduction order.
        let expected: f64 = input.iter().map(|&v| f64::from(v)).sum();
        let rows = 5;
        let input = input.repeat(rows);
        let mut gpu =
            projection_executor(ComputePolicy::Vulkan, [&projection], rows, pool).unwrap();
        let mut device_calls = 0;
        let [actual] = project(&mut gpu, [&projection], &input, rows, &mut device_calls).unwrap();
        assert_eq!(device_calls, 1);
        assert_eq!(actual.len(), rows * 2);
        for value in actual {
            let error = (f64::from(value) - expected).abs();
            assert!(
                error < 0.003 && error < 5e-4 * expected.abs(),
                "{value} vs {expected}"
            );
        }
    }

    #[test]
    #[ignore = "requires the released T5Gemma checkpoint and pinned F32 Astribot text fixture"]
    fn text_encoder_released_checkpoint_matches_official_features() {
        #[derive(Deserialize)]
        struct OracleInput {
            prompt: String,
            token_ids: Vec<u32>,
        }

        fn local_path(key: &str) -> PathBuf {
            std::env::var_os(key)
                .map(PathBuf::from)
                .unwrap_or_else(|| panic!("Set {key} to run the released T5Gemma parity test"))
        }

        let policy = match std::env::var("RMI_T5GEMMA_COMPUTE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("cpu") => ComputePolicy::Cpu,
            Ok("auto") => ComputePolicy::Auto,
            Ok("vulkan") => ComputePolicy::Vulkan,
            other => panic!("Invalid RMI_T5GEMMA_COMPUTE: {other:?}"),
        };
        #[cfg(feature = "vulkan")]
        if policy != ComputePolicy::Cpu {
            crate::ops::enable_gpu();
        }
        let threads = std::env::var("RMI_T5GEMMA_THREADS")
            .ok()
            .map_or(2, |n| n.parse().unwrap());
        let fixture = local_path("RMI_T5GEMMA_FIXTURE");
        let input: OracleInput = read_json(&fixture.join("input.json"), 64 * 1024).unwrap();
        assert_eq!(input.token_ids.len(), 154);
        let oracle = SafetensorSource::open(&[fixture.join("features.safetensors")]).unwrap();
        let expected = load_float_values(&oracle, "text", &[3584, 154]).unwrap();

        let start = std::time::Instant::now();
        let encoder = TextEncoder::open(
            &local_path("RMI_T5GEMMA_MODEL"),
            Arc::new(ComputePool::new(threads)),
            policy,
        )
        .unwrap();
        assert_eq!(encoder.hidden_size(), 3584);
        assert_eq!(encoder.tokenize(&input.prompt).unwrap(), input.token_ids);
        let load = start.elapsed();
        let (token_ids, rows) = encoder.encode(&input.prompt).unwrap();
        let encode = start.elapsed() - load;
        assert_eq!(token_ids, input.token_ids);
        assert_eq!(rows.len(), token_ids.len());
        assert!(rows.iter().all(|row| row.len() == 3584));
        let mut errors_sq = 0.0;
        let mut oracle_sq = 0.0;
        let mut max_abs = 0.0f64;
        for (actual, expected) in rows.into_iter().flatten().zip(expected) {
            assert!(actual.is_finite() && expected.is_finite());
            let error = (f64::from(actual) - f64::from(expected)).abs();
            errors_sq += error * error;
            oracle_sq += f64::from(expected).powi(2);
            max_abs = max_abs.max(error);
        }
        let relative_rmse = (errors_sq / oracle_sq).sqrt();
        eprintln!(
            "T5Gemma {policy:?} {threads} threads, load {load:?}, encode {encode:?}, 154 exact \
             token IDs, max abs {max_abs:.8}, relative RMSE {relative_rmse:.8}"
        );
        assert!(max_abs < 0.003 && relative_rmse < 5e-4);
    }
}
