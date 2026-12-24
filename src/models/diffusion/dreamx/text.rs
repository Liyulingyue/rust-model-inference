use std::sync::Arc;

use serde_json::Value;
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::{
    attention_online_with_bias, gelu_inplace, load_float_values, rms_norm_rows, AttentionSpec,
    Linear,
};

const TEXT_CONTEXT: usize = 512;
const TEXT_DIM: usize = 4096;
const TEXT_FFN: usize = 10240;
const TEXT_HEADS: usize = 64;
const TEXT_LAYERS: usize = 24;
const TEXT_VOCAB: usize = 256384;
const TEXT_BUCKETS: usize = 32;
const TEXT_EPSILON: f32 = 1e-6;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizedText {
    pub ids: Vec<u32>,
    pub real_len: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextConditioning {
    pub positive: Vec<f32>,
    pub negative: Vec<f32>,
    pub positive_len: usize,
    pub negative_len: usize,
}

#[derive(Clone, Copy)]
pub(in crate::models::diffusion) struct TextDimensions {
    context: usize,
    dim: usize,
    ffn: usize,
    heads: usize,
    layers: usize,
    vocab: usize,
    buckets: usize,
}

struct TextPrefixSource {
    source: Arc<dyn TensorSource>,
}

impl TextPrefixSource {
    fn mapped(&self, name: &str) -> String {
        name.strip_prefix("dreamx.text")
            .filter(|suffix| suffix.is_empty() || suffix.starts_with('.'))
            .map(|suffix| format!("astronex.text{suffix}"))
            .unwrap_or_else(|| name.to_owned())
    }
}

impl TensorSource for TextPrefixSource {
    fn metadata(&self, key: &str) -> Option<&crate::core::tensor::MetaValue> {
        self.source.metadata(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&crate::core::tensor::TensorInfo> {
        self.source.tensor_info(&self.mapped(name))
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.source.tensor_slice(&self.mapped(name))
    }
}

impl TextDimensions {
    pub(in crate::models::diffusion) const RELEASED: Self = Self {
        context: TEXT_CONTEXT,
        dim: TEXT_DIM,
        ffn: TEXT_FFN,
        heads: TEXT_HEADS,
        layers: TEXT_LAYERS,
        vocab: TEXT_VOCAB,
        buckets: TEXT_BUCKETS,
    };

    fn validate(self) -> Result<(), String> {
        if self.context == 0
            || self.dim == 0
            || self.ffn == 0
            || self.heads == 0
            || self.layers == 0
            || self.vocab == 0
            || self.buckets < 4
            || self.buckets % 2 != 0
            || self.dim % self.heads != 0
        {
            return Err("Invalid DreamX text dimensions".into());
        }
        Ok(())
    }
}

pub(in crate::models::diffusion) struct TextBlock<'a> {
    norm1: Vec<f32>,
    query: Linear<'a>,
    key: Linear<'a>,
    value: Linear<'a>,
    output: Linear<'a>,
    norm2: Vec<f32>,
    gate: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
    position: Vec<f32>,
}

/// Forward a projection, cross-checking a device result against the CPU
/// kernel when the caller asked for it.
fn project(
    pool: &ComputePool,
    linear: &Linear<'_>,
    input: &[f32],
    rows: usize,
    verified: bool,
) -> Result<Vec<f32>, String> {
    if verified {
        linear.forward_verified(pool, input, rows)
    } else {
        linear.forward(pool, input, rows)
    }
}

impl<'a> TextBlock<'a> {
    pub(in crate::models::diffusion) fn load(
        source: &'a dyn TensorSource,
        prefix: &str,
        layer: usize,
        dimensions: TextDimensions,
    ) -> Result<Self, String> {
        let name = |suffix: &str| format!("{prefix}.blocks.{layer}.{suffix}");
        Ok(Self {
            norm1: load_float_values(source, &name("norm1.weight"), &[dimensions.dim as u64])?,
            query: Linear::from_source(
                source,
                &name("attn.q.weight"),
                None,
                dimensions.dim,
                dimensions.dim,
            )?,
            key: Linear::from_source(
                source,
                &name("attn.k.weight"),
                None,
                dimensions.dim,
                dimensions.dim,
            )?,
            value: Linear::from_source(
                source,
                &name("attn.v.weight"),
                None,
                dimensions.dim,
                dimensions.dim,
            )?,
            output: Linear::from_source(
                source,
                &name("attn.o.weight"),
                None,
                dimensions.dim,
                dimensions.dim,
            )?,
            norm2: load_float_values(source, &name("norm2.weight"), &[dimensions.dim as u64])?,
            gate: Linear::from_source(
                source,
                &name("ffn.gate.0.weight"),
                None,
                dimensions.dim,
                dimensions.ffn,
            )?,
            up: Linear::from_source(
                source,
                &name("ffn.fc1.weight"),
                None,
                dimensions.dim,
                dimensions.ffn,
            )?,
            down: Linear::from_source(
                source,
                &name("ffn.fc2.weight"),
                None,
                dimensions.ffn,
                dimensions.dim,
            )?,
            position: load_float_values(
                source,
                &name("pos_embedding.embedding.weight"),
                &[dimensions.heads as u64, dimensions.buckets as u64],
            )?,
        })
    }

    fn forward(
        &self,
        pool: &ComputePool,
        hidden: &mut [f32],
        tokens: usize,
        dimensions: TextDimensions,
        verified: bool,
    ) -> Result<(), String> {
        self.forward_with(hidden, tokens, dimensions, |linear, rows| {
            project(pool, linear, rows, tokens, verified)
        })
    }

    pub(in crate::models::diffusion) fn projections(&self) -> [&Linear<'a>; 7] {
        [
            &self.query,
            &self.key,
            &self.value,
            &self.output,
            &self.gate,
            &self.up,
            &self.down,
        ]
    }

    pub(in crate::models::diffusion) fn forward_with(
        &self,
        hidden: &mut [f32],
        tokens: usize,
        dimensions: TextDimensions,
        mut project: impl FnMut(&Linear<'a>, &[f32]) -> Result<Vec<f32>, String>,
    ) -> Result<(), String> {
        let normed = rms_norm_rows(hidden, tokens, &self.norm1, TEXT_EPSILON)?;
        let query = project(&self.query, &normed)?;
        let key = project(&self.key, &normed)?;
        let value = project(&self.value, &normed)?;
        let bias = relative_attention_bias(&self.position, tokens, dimensions)?;
        let attention = attention_online_with_bias(
            &query,
            &key,
            &value,
            &bias,
            AttentionSpec {
                query_tokens: tokens,
                key_tokens: tokens,
                query_heads: dimensions.heads,
                key_value_heads: dimensions.heads,
                head_dim: dimensions.dim / dimensions.heads,
                causal: false,
                scale: 1.0,
            },
        )?;
        let projected = project(&self.output, &attention)?;
        for (hidden, residual) in hidden.iter_mut().zip(projected) {
            *hidden += residual;
        }

        let normed = rms_norm_rows(hidden, tokens, &self.norm2, TEXT_EPSILON)?;
        let mut gate = project(&self.gate, &normed)?;
        // UMT5's frozen config selects `gelu_new` (the tanh approximation).
        // Keep the strict parity path on the same scalar operation ordering as
        // the independent Oracle; the generic activation helper may dispatch to
        // NEON even when RMI_SCALAR is set and uses a computed sqrt constant.
        if crate::ops::scalar_mode() {
            gelu_new_scalar_inplace(&mut gate);
        } else {
            gelu_inplace(&mut gate);
        }
        let up = project(&self.up, &normed)?;
        for (gate, up) in gate.iter_mut().zip(up) {
            *gate *= up;
        }
        let projected = project(&self.down, &gate)?;
        for (hidden, residual) in hidden.iter_mut().zip(projected) {
            *hidden += residual;
        }
        Ok(())
    }
}

#[inline]
fn gelu_new_scalar_inplace(values: &mut [f32]) {
    // This is the NewGELU formula used by transformers' `gelu_new`.  Spell the
    // operations out to match tools/oracle/astronex_world/scalar.c: the
    // constant is intentionally the rounded F32 form of sqrt(2/pi), and the
    // cube is evaluated before multiplying by 0.044715.
    const SQRT_2_OVER_PI: f32 = 0.797_884_560_802_865_4_f32;
    for value in values {
        let x = *value;
        let cube = (x * x) * x;
        let z = SQRT_2_OVER_PI * (x + 0.044_715f32 * cube);
        *value = 0.5f32 * x * (1.0f32 + z.tanh());
    }
}

pub struct DreamXTextEncoder {
    _source: Option<Arc<dyn TensorSource>>,
    tokenizer: Tokenizer,
    dimensions: TextDimensions,
    embedding: Linear<'static>,
    blocks: Vec<TextBlock<'static>>,
    norm: Vec<f32>,
    pool: Arc<ComputePool>,
    /// Cross-check every device projection against the CPU kernel. A device
    /// that intermittently returns the numbers of an earlier call (TODO-044)
    /// poisons every prompt that follows, and the check costs nothing when
    /// the projection runs on the CPU.
    verified: bool,
}

impl DreamXTextEncoder {
    /// Load a bundle using the released Wan UMT5-XXL tensor layout.
    pub(in crate::models::diffusion) fn load_wan_component(
        source: Arc<dyn TensorSource>,
        tokenizer_json: &str,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        // The encoder retains the Arc for the lifetime of its mmap-backed weights.
        let source_ref = unsafe { &*Arc::as_ptr(&source) };
        Self::load_with_dimensions(
            Some(source),
            source_ref,
            tokenizer_json,
            pool,
            TextDimensions::RELEASED,
        )
    }

    pub(in crate::models::diffusion) fn encode_with_budget(
        &self,
        text: &str,
        budget: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        if budget == 0 || budget > self.dimensions.context {
            return Err("UMT5 token budget exceeds the configured context".into());
        }
        let mut tokenizer = self.tokenizer.clone();
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: budget,
                ..TruncationParams::default()
            }))
            .map_err(|error| error.to_string())?;
        let encoded = tokenizer
            .encode(text, true)
            .map_err(|error| error.to_string())?;
        let ids = encoded.get_ids().to_vec();
        if ids.last() != Some(&1) {
            return Err("UMT5 tokenizer output must end in EOS".into());
        }
        let tokens = TokenizedText {
            real_len: ids.len(),
            ids,
        };
        let mut output = self.encode_tokens(&tokens)?;
        output.truncate(budget * self.dimensions.dim);
        Ok((tokens.ids, output))
    }

    pub fn load(source: Arc<dyn TensorSource>, pool: Arc<ComputePool>) -> Result<Self, String> {
        let tokenizer_json = source
            .metadata("dreamx.tokenizer.json")
            .and_then(|value| value.to_string_val())
            .ok_or("Invalid DreamX metadata dreamx.tokenizer.json: expected string")?
            .to_owned();
        // The Arc is retained by the returned model, so these mmap-backed slices
        // outlive every Weight created below.
        let source_ref: &'static dyn TensorSource = unsafe { &*Arc::as_ptr(&source) };
        Self::load_with_dimensions(
            Some(source),
            source_ref,
            &tokenizer_json,
            pool,
            TextDimensions::RELEASED,
        )
    }

    /// Load the frozen UMT5-xxl component used by Astronex-World.
    ///
    /// The source is converted to the existing DreamX suffix contract by the
    /// small prefix adapter above. This keeps the public encoder and all old
    /// DreamX callers unchanged while making the Astronex contract explicit.
    pub fn load_astronex(
        source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let tokenizer_json = source
            .metadata("astronex.tokenizer.json")
            .and_then(|value| value.to_string_val())
            .ok_or("Invalid Astronex metadata astronex.tokenizer.json: expected string")?
            .to_owned();
        let config_json = source
            .metadata("astronex.text.config_json")
            .or_else(|| source.metadata("astronex.text.config.json"))
            .or_else(|| source.metadata("astronex.text.config"))
            .and_then(|value| value.to_string_val())
            .ok_or("Invalid Astronex metadata astronex.text.config_json: expected string")?;
        let dimensions = astronex_text_dimensions(config_json)?;
        let prefixed: Arc<dyn TensorSource> = Arc::new(TextPrefixSource { source });
        let source_ref: &'static dyn TensorSource = unsafe { &*Arc::as_ptr(&prefixed) };
        Self::load_with_dimensions(
            Some(prefixed),
            source_ref,
            &tokenizer_json,
            pool,
            dimensions,
        )
    }

    fn load_with_dimensions(
        source_owner: Option<Arc<dyn TensorSource>>,
        source: &'static dyn TensorSource,
        tokenizer_json: &str,
        pool: Arc<ComputePool>,
        dimensions: TextDimensions,
    ) -> Result<Self, String> {
        dimensions.validate()?;
        let tokenizer = configured_tokenizer(tokenizer_json, dimensions.context)?;
        let embedding = Linear::from_source(
            source,
            "dreamx.text.token_embedding.weight",
            None,
            dimensions.dim,
            dimensions.vocab,
        )?;
        let mut blocks = Vec::with_capacity(dimensions.layers);
        for layer in 0..dimensions.layers {
            blocks.push(TextBlock::load(source, "dreamx.text", layer, dimensions)?);
        }
        let norm = load_float_values(source, "dreamx.text.norm.weight", &[dimensions.dim as u64])?;
        Ok(Self {
            _source: source_owner,
            tokenizer,
            dimensions,
            embedding,
            blocks,
            norm,
            pool,
            verified: false,
        })
    }

    /// Ask the encoder to repair a device projection the CPU kernel does not
    /// agree with.
    ///
    /// Some devices intermittently return the numbers of an earlier call
    /// (TODO-044). A text tower that is wrong poisons every prompt that
    /// follows it, and the repair costs nothing when the projection runs on
    /// the CPU.
    pub(in crate::models::diffusion) fn enable_device_check(&mut self) {
        self.verified = true;
    }

    pub fn tokenize(&self, text: &str) -> Result<TokenizedText, String> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|error| format!("DreamX tokenization failed: {error}"))?;
        if encoding.get_ids().len() != self.dimensions.context
            || encoding.get_attention_mask().len() != self.dimensions.context
        {
            return Err("DreamX tokenizer did not produce the configured context length".into());
        }
        let real_len = encoding
            .get_attention_mask()
            .iter()
            .map(|&value| value as usize)
            .sum();
        Ok(TokenizedText {
            ids: encoding.get_ids().to_vec(),
            real_len,
        })
    }

    pub fn encode(&self, prompt: &str, negative_prompt: &str) -> Result<TextConditioning, String> {
        let positive = self.tokenize(prompt)?;
        let negative = self.tokenize(negative_prompt)?;
        Ok(TextConditioning {
            positive: self.encode_tokens(&positive)?,
            negative: self.encode_tokens(&negative)?,
            positive_len: positive.real_len,
            negative_len: negative.real_len,
        })
    }

    fn encode_tokens(&self, tokens: &TokenizedText) -> Result<Vec<f32>, String> {
        let mut output = vec![0.0; self.dimensions.context * self.dimensions.dim];
        if tokens.real_len == 0 {
            return Ok(output);
        }
        let mut hidden = vec![0.0; tokens.real_len * self.dimensions.dim];
        for (row, &token_id) in tokens.ids[..tokens.real_len].iter().enumerate() {
            self.embedding.embedding_lookup(
                token_id,
                &mut hidden[row * self.dimensions.dim..(row + 1) * self.dimensions.dim],
            )?;
        }
        trace_text_checkpoint(
            "astronex.text.embedding",
            None,
            &[tokens.real_len, self.dimensions.dim],
            &hidden,
        )?;
        for (layer, block) in self.blocks.iter().enumerate() {
            block.forward(
                &self.pool,
                &mut hidden,
                tokens.real_len,
                self.dimensions,
                self.verified,
            )?;
            trace_text_checkpoint(
                &format!("astronex.text.blocks.{layer}.residual2"),
                Some(layer),
                &[tokens.real_len, self.dimensions.dim],
                &hidden,
            )?;
        }
        let hidden = rms_norm_rows(&hidden, tokens.real_len, &self.norm, TEXT_EPSILON)?;
        trace_text_checkpoint(
            "astronex.text.output",
            None,
            &[tokens.real_len, self.dimensions.dim],
            &hidden,
        )?;
        output[..hidden.len()].copy_from_slice(&hidden);
        Ok(output)
    }

    #[cfg(test)]
    fn testing(tokenizer_json: &str) -> Result<Self, String> {
        let dimensions = TextDimensions {
            context: TEXT_CONTEXT,
            dim: 4,
            ffn: 8,
            heads: 2,
            layers: 1,
            vocab: 7,
            buckets: 4,
        };
        let linear = |n_in: usize, n_out: usize, seed: usize| {
            let values: Vec<f32> = (0..n_in * n_out)
                .map(|index| (((index + seed) * 13 % 17) as f32 - 8.0) / 32.0)
                .collect();
            let mut weight = crate::ops::kernel::Weight::from_quantized(
                crate::ops::kernel::QuantizedTensor::F32 {
                    data: values,
                    n_in: 0,
                    n_out: 0,
                },
            );
            weight.n_in = n_in;
            weight.n_out = n_out;
            Linear::from_weight(weight, None)
        };
        let block = TextBlock {
            norm1: vec![1.0; dimensions.dim],
            query: linear(dimensions.dim, dimensions.dim, 1)?,
            key: linear(dimensions.dim, dimensions.dim, 2)?,
            value: linear(dimensions.dim, dimensions.dim, 3)?,
            output: linear(dimensions.dim, dimensions.dim, 4)?,
            norm2: vec![1.0; dimensions.dim],
            gate: linear(dimensions.dim, dimensions.ffn, 5)?,
            up: linear(dimensions.dim, dimensions.ffn, 6)?,
            down: linear(dimensions.ffn, dimensions.dim, 7)?,
            position: vec![0.0; dimensions.buckets * dimensions.heads],
        };
        Ok(Self {
            _source: None,
            tokenizer: configured_tokenizer(tokenizer_json, dimensions.context)?,
            dimensions,
            embedding: linear(dimensions.dim, dimensions.vocab, 0)?,
            blocks: vec![block],
            norm: vec![1.0; dimensions.dim],
            pool: Arc::new(ComputePool::new(2)),
            verified: false,
        })
    }
}

fn astronex_text_dimensions(config_json: &str) -> Result<TextDimensions, String> {
    let config: Value = serde_json::from_str(config_json)
        .map_err(|error| format!("Invalid Astronex UMT5 config JSON: {error}"))?;
    let require_usize = |name: &str| {
        config[name]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| format!("Astronex UMT5 config missing integer {name}"))
    };
    let dimensions = TextDimensions {
        context: 512,
        dim: require_usize("d_model")?,
        ffn: require_usize("d_ff")?,
        heads: require_usize("num_heads")?,
        layers: require_usize("num_layers")?,
        vocab: require_usize("vocab_size")?,
        buckets: require_usize("relative_attention_num_buckets")?,
    };
    dimensions.validate()?;
    if dimensions.context != TextDimensions::RELEASED.context
        || dimensions.dim != TextDimensions::RELEASED.dim
        || dimensions.ffn != TextDimensions::RELEASED.ffn
        || dimensions.heads != TextDimensions::RELEASED.heads
        || dimensions.layers != TextDimensions::RELEASED.layers
        || dimensions.vocab != TextDimensions::RELEASED.vocab
        || dimensions.buckets != TextDimensions::RELEASED.buckets
    {
        return Err("Astronex UMT5 config dimensions do not match UMT5-XXL".into());
    }
    let check = |name: &str, expected: &str| {
        (config[name].as_str() == Some(expected))
            .then_some(())
            .ok_or_else(|| format!("Astronex UMT5 config {name} must be {expected}"))
    };
    check("model_type", "umt5")?;
    check("dense_act_fn", "gelu_new")?;
    check("feed_forward_proj", "gated-gelu")?;
    if config["architectures"]
        .as_array()
        .is_none_or(|values| !values.iter().any(|value| value == "UMT5EncoderModel"))
        || config["d_kv"].as_u64() != Some(64)
        || config["relative_attention_max_distance"].as_u64() != Some(128)
        || config["pad_token_id"].as_u64() != Some(0)
        || config["layer_norm_epsilon"]
            .as_f64()
            .map(|value| value as f32)
            != Some(TEXT_EPSILON)
    {
        return Err("Astronex UMT5 config does not match the frozen encoder contract".into());
    }
    Ok(dimensions)
}

#[cfg(feature = "parity-trace")]
fn trace_text_checkpoint(
    name: &str,
    layer: Option<usize>,
    shape: &[usize],
    values: &[f32],
) -> Result<(), String> {
    if crate::parity_trace::enabled(name) {
        crate::parity_trace::checkpoint(name, layer, shape, values)
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

#[cfg(not(feature = "parity-trace"))]
fn trace_text_checkpoint(
    _name: &str,
    _layer: Option<usize>,
    _shape: &[usize],
    _values: &[f32],
) -> Result<(), String> {
    Ok(())
}

fn configured_tokenizer(json: &str, context: usize) -> Result<Tokenizer, String> {
    let mut tokenizer = Tokenizer::from_bytes(json.as_bytes())
        .map_err(|error| format!("Invalid DreamX tokenizer JSON: {error}"))?;
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: context,
            ..TruncationParams::default()
        }))
        .map_err(|error| format!("Invalid DreamX tokenizer truncation: {error}"))?;
    tokenizer.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::Fixed(context),
        pad_id: 0,
        pad_token: "<pad>".into(),
        ..PaddingParams::default()
    }));
    Ok(tokenizer)
}

fn relative_attention_bias(
    embedding: &[f32],
    tokens: usize,
    dimensions: TextDimensions,
) -> Result<Vec<f32>, String> {
    if embedding.len() != dimensions.buckets * dimensions.heads || tokens == 0 {
        return Err("Invalid DreamX relative-position embedding".into());
    }
    let mut bias = vec![0.0; dimensions.heads * tokens * tokens];
    for head in 0..dimensions.heads {
        for query in 0..tokens {
            for key in 0..tokens {
                let bucket = relative_position_bucket(
                    key as isize - query as isize,
                    dimensions.buckets,
                    128,
                );
                bias[(head * tokens + query) * tokens + key] =
                    embedding[bucket * dimensions.heads + head];
            }
        }
    }
    Ok(bias)
}

fn relative_position_bucket(position: isize, buckets: usize, max_distance: usize) -> usize {
    let half = buckets / 2;
    let direction = usize::from(position > 0) * half;
    let distance = position.unsigned_abs();
    let max_exact = half / 2;
    if distance < max_exact {
        return direction + distance;
    }
    let logarithmic = max_exact
        + ((distance as f32 / max_exact as f32).ln()
            / (max_distance as f32 / max_exact as f32).ln()
            * (half - max_exact) as f32) as usize;
    direction + logarithmic.min(half - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_TEXT_DIM: usize = 4;
    const TOKENIZER_JSON: &str = r#"{
        "version":"1.0",
        "truncation":null,
        "padding":null,
        "added_tokens":[],
        "normalizer":null,
        "pre_tokenizer":{"type":"Whitespace"},
        "post_processor":null,
        "decoder":null,
        "model":{"type":"WordLevel","vocab":{"<pad>":0,"<unk>":1,"a":2,"person":3,"speaking":4,"rain":5,"static":6},"unk_token":"<unk>"}
    }"#;

    fn tiny_text_encoder() -> DreamXTextEncoder {
        DreamXTextEncoder::testing(TOKENIZER_JSON).unwrap()
    }

    #[test]
    fn tokenizer_encodes_and_pads_to_512() {
        let encoder = tiny_text_encoder();
        let encoded = encoder.tokenize("a person speaking").unwrap();
        assert_eq!(encoded.ids.len(), 512);
        assert_eq!(encoded.real_len, 3);
        assert!(encoded.ids[encoded.real_len..].iter().all(|&id| id == 0));
    }

    #[test]
    #[ignore = "requires the actual Astronex components GGUF"]
    fn astronex_checkpoint_tokenizer_matches_official_ids_masks_and_truncation() {
        let source =
            crate::GGUFLoader::from_file("models/Astronex-World/mmproj-Astronex-World.gguf")
                .unwrap();
        let json = source
            .metadata("astronex.tokenizer.json")
            .unwrap()
            .to_string_val()
            .unwrap();
        let tokenizer = configured_tokenizer(json, 512).unwrap();
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../tools/oracle/astronex_world/fixtures/tokenizer_ids.json"
        ))
        .unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let encoding = tokenizer
                .encode(case["text"].as_str().unwrap(), true)
                .unwrap();
            let expected: Vec<u32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap() as u32)
                .collect();
            let length = case["real_len"].as_u64().unwrap() as usize;
            assert_eq!(encoding.get_ids().len(), 512);
            assert_eq!(
                &encoding.get_ids()[..length],
                expected.as_slice(),
                "{}",
                case["name"]
            );
            assert!(encoding.get_ids()[length..].iter().all(|&id| id == 0));
            assert!(encoding.get_attention_mask()[..length]
                .iter()
                .all(|&mask| mask == 1));
            assert!(encoding.get_attention_mask()[length..]
                .iter()
                .all(|&mask| mask == 0));
        }
    }

    #[test]
    fn text_encoder_returns_positive_and_negative_context() {
        let out = tiny_text_encoder().encode("rain", "static").unwrap();
        assert_eq!(out.positive.len(), 512 * TINY_TEXT_DIM);
        assert_eq!(out.negative.len(), 512 * TINY_TEXT_DIM);
        assert_eq!((out.positive_len, out.negative_len), (1, 1));
        assert!(out.positive[TINY_TEXT_DIM..]
            .iter()
            .all(|&value| value == 0.0));
        assert!(out.negative[TINY_TEXT_DIM..]
            .iter()
            .all(|&value| value == 0.0));
    }

    #[test]
    fn astronex_text_prefix_is_explicit() {
        struct Empty;
        impl TensorSource for Empty {
            fn metadata(&self, _key: &str) -> Option<&crate::core::tensor::MetaValue> {
                None
            }
            fn tensor_info(&self, _name: &str) -> Option<&crate::core::tensor::TensorInfo> {
                None
            }
            fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
                None
            }
        }
        let source = TextPrefixSource {
            source: Arc::new(Empty),
        };
        assert_eq!(
            source.mapped("dreamx.text.blocks.0.attn.q.weight"),
            "astronex.text.blocks.0.attn.q.weight"
        );
        assert_eq!(
            source.mapped("dreamx.textual.weight"),
            "dreamx.textual.weight"
        );
    }

    #[test]
    fn astronex_text_config_rejects_nearby_architectures() {
        let config = r#"{
            "model_type":"t5",
            "architectures":["T5EncoderModel"],
            "d_model":4096,
            "d_ff":10240,
            "d_kv":64,
            "num_heads":64,
            "num_layers":24,
            "vocab_size":256384,
            "relative_attention_num_buckets":32,
            "relative_attention_max_distance":128,
            "pad_token_id":0,
            "dense_act_fn":"gelu_new",
            "feed_forward_proj":"gated-gelu"
        }"#;
        assert!(astronex_text_dimensions(config).is_err());
    }

    #[test]
    fn scalar_gelu_new_matches_oracle_bits() {
        let mut values = [1.0f32, -1.0, 5.0, -5.0];
        gelu_new_scalar_inplace(&mut values);
        assert_eq!(
            values.map(f32::to_bits),
            [0x3f57_585c, 0xbe22_9e90, 0x409f_ffff, 0xb4a0_0000]
        );
    }
}
