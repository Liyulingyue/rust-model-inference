//! Shapes after conversion, in GGUF order. Convolutions are flattened to
//! projections. The original per-head DiT QKV interleave is preserved.
use super::{matches_model, Variant};
use crate::core::tensor::{f32_tensor_bytes, GGMLType, MetaValue, TensorSource};
use crate::ops::kernel::Weight;
use crate::ops::nn::{load_float_values, Linear};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use tokenizers::{AddedToken, Tokenizer};

pub(super) const REVISION: &str = "12253298adb81e36757eabebb81d2ba1c0cc70cc";
const TOKENIZER_HASH: &str = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7";

pub(super) fn metadata(source: &dyn TensorSource) -> Result<(Variant, GGMLType), String> {
    let get = |k| source.metadata(k).and_then(MetaValue::to_string_val);
    if !matches_model(source) || get("minimax_h3.revision") != Some(REVISION) {
        return Err("expected MiniMax-H3 GGUF at the supported revision".into());
    }
    let unsigned = |key: &str| {
        source.metadata(key).and_then(|v| match v {
            MetaValue::Uint32(x) => Some(u64::from(*x)),
            MetaValue::Uint64(x) => Some(*x),
            _ => None,
        })
    };
    for (key, want) in [
        ("text_layer", 50),
        ("block_count", 50),
        ("embedding_length", 5376),
    ] {
        if unsigned(&format!("minimax_h3.{key}")) != Some(want) {
            return Err(format!("MiniMax-H3 {key} must be {want}"));
        }
    }
    let variant = match get("minimax_h3.partition") {
        Some("fl2va") => Variant::Fl2va,
        Some("ref2va") => Variant::Ref2va,
        _ => return Err("missing or unsupported MiniMax-H3 partition".into()),
    };
    let (format, file_type) = match get("minimax_h3.format") {
        Some("f32") => (GGMLType::F32, 0),
        Some("f16") => (GGMLType::F16, 1),
        Some("bf16") => (GGMLType::BF16, 32),
        Some("q8_0") => (GGMLType::Q8_0, 7),
        Some("q4_0") => (GGMLType::Q4_0, 2),
        Some("q4_1") => (GGMLType::Q4_1, 3),
        Some("q4_k") => (GGMLType::Q4K, 14),
        Some("q5_k") => (GGMLType::Q5K, 16),
        Some("q6_k") => (GGMLType::Q6K, 18),
        _ => return Err("missing or unsupported MiniMax-H3 format".into()),
    };
    if unsigned("general.file_type") != Some(file_type) {
        return Err("general.file_type disagrees with minimax_h3.format".into());
    }
    Ok((variant, format))
}

pub(super) fn tokenizer(json: &str) -> Result<Tokenizer, String> {
    if format!("{:x}", Sha256::digest(json.as_bytes())) != TOKENIZER_HASH {
        return Err("wrong MiniMax-H3 tokenizer.json".into());
    }
    let mut t = Tokenizer::from_bytes(json.as_bytes()).map_err(|e| e.to_string())?;
    // Additional specials live only in tokenizer_config.json, after <think>.
    let tokens = [
        "<d>",
        "</d>",
        "<|cutoff|>",
        "<|lyrics_start|>",
        "<|lyrics_end|>",
        "<|caption_start|>",
        "<|caption_end|>",
    ];
    let specials = tokens.map(|s| AddedToken::from(s, true));
    t.add_special_tokens(specials).map_err(|e| e.to_string())?;
    if tokens
        .iter()
        .enumerate()
        .any(|(i, s)| t.token_to_id(s) != Some(151669 + i as u32))
        || t.get_vocab_size(true) != 151676
    {
        return Err("incompatible H3 special tokens".into());
    }
    Ok(t)
}

type Shapes = BTreeMap<String, Vec<u64>>;

#[derive(Default)]
struct Schema(Shapes);
impl Schema {
    fn vec(&mut self, key: &str, width: u64) {
        self.0.insert(key.into(), vec![width]);
    }
    fn affine(&mut self, key: &str, width: u64) {
        self.vec(&format!("{key}.weight"), width);
        self.vec(&format!("{key}.bias"), width);
    }
    fn matrix(&mut self, key: &str, input: u64, output: u64) {
        self.0.insert(format!("{key}.weight"), vec![input, output]);
    }
    fn linear(&mut self, key: &str, input: u64, output: u64) {
        self.matrix(key, input, output);
        self.vec(&format!("{key}.bias"), output);
    }
    fn text(&mut self) {
        self.matrix("text.embed_tokens", 5120, 151936);
        for i in 0..50 {
            let p = format!("text.layers.{i}");
            self.vec(&format!("{p}.input_layernorm.weight"), 5120);
            self.vec(&format!("{p}.post_attention_layernorm.weight"), 5120);
            for (proj, width) in [("q", 8192), ("k", 1024), ("v", 1024)] {
                self.matrix(&format!("{p}.self_attn.{proj}_proj"), 5120, width);
            }
            self.matrix(&format!("{p}.self_attn.o_proj"), 8192, 5120);
            for proj in ["q", "k"] {
                self.vec(&format!("{p}.self_attn.{proj}_norm.weight"), 128);
            }
            for proj in ["gate", "up"] {
                self.matrix(&format!("{p}.mlp.{proj}_proj"), 5120, 25600);
            }
            self.matrix(&format!("{p}.mlp.down_proj"), 25600, 5120);
        }
        self.linear("vision.patch_embed.proj", 1536, 1152);
        self.matrix("vision.pos_embed", 1152, 2304);
        for i in 0..27 {
            let p = format!("vision.blocks.{i}");
            for n in 1..=2 {
                self.affine(&format!("{p}.norm{n}"), 1152);
            }
            self.linear(&format!("{p}.attn.qkv"), 1152, 3456);
            self.linear(&format!("{p}.attn.proj"), 1152, 1152);
            self.linear(&format!("{p}.mlp.linear_fc1"), 1152, 4304);
            self.linear(&format!("{p}.mlp.linear_fc2"), 4304, 1152);
        }
        for i in 0..4 {
            let p = if i == 3 {
                "vision.merger".into()
            } else {
                format!("vision.deepstack_merger_list.{i}")
            };
            self.affine(&format!("{p}.norm"), if i == 3 { 1152 } else { 4608 });
            self.linear(&format!("{p}.linear_fc1"), 4608, 4608);
            self.linear(&format!("{p}.linear_fc2"), 4608, 5120);
        }
    }
    fn dit(&mut self, p: &str) {
        self.vec(&format!("{p}.rope.inv_freq"), 16);
        for (name, input, output) in [
            ("time_embedder.proj_in", 256, 5376),
            ("time_embedder.proj_out", 5376, 2688),
            ("video_patch_proj", 96, 5376),
            ("audio_patch_proj", 32, 5376),
            ("condition_proj", 5120, 5376),
            ("final_layer.adaln_proj.linear", 2688, 10752),
            ("final_layer.audio_out", 5376, 32),
            ("final_layer.video_out", 5376, 96),
        ] {
            self.linear(&format!("{p}.{name}"), input, output);
        }
        self.vec(&format!("{p}.token_refiner.final_norm.weight"), 5376);
        self.vec(&format!("{p}.final_layer.norm.weight"), 5376);
        for (stack, n) in [("blocks", 50), ("token_refiner.blocks", 2)] {
            for i in 0..n {
                let b = format!("{p}.{stack}.{i}");
                if stack == "blocks" {
                    self.linear(&format!("{b}.adaln_proj.linear"), 2688, 96768);
                }
                for proj in ["q", "k"] {
                    self.vec(&format!("{b}.attn.{proj}_norm.weight"), 128);
                }
                self.matrix(&format!("{b}.attn.qkv_proj"), 5376, 21504);
                self.matrix(&format!("{b}.attn.out_proj"), 7168, 5376);
                self.matrix(&format!("{b}.mlp.fc1"), 5376, 28672);
                self.matrix(&format!("{b}.mlp.fc2"), 14336, 5376);
                for n in 1..=2 {
                    self.vec(&format!("{b}.norm{n}.weight"), 5376);
                }
            }
        }
    }
    fn video(&mut self) {
        self.linear("video.encoder.conv_in", 3 * 27, 128);
        let mut input = 128;
        for (i, output) in [128, 256, 256, 512, 512, 1024].into_iter().enumerate() {
            let p = format!("video.encoder.down.{i}");
            for j in 0..2 {
                let b = format!("{p}.block.{j}");
                self.affine(&format!("{b}.norm1"), input);
                self.affine(&format!("{b}.norm2"), output);
                self.linear(&format!("{b}.conv1"), input * 27, output);
                self.linear(&format!("{b}.conv2"), output * 27, output);
                if input != output {
                    self.linear(&format!("{b}.nin_shortcut"), input, output);
                }
                input = output;
            }
            if i < 4 {
                self.linear(&format!("{p}.downsample.conv"), output * 27, output);
            }
        }
        self.affine("video.encoder.norm_out", 1024);
        self.linear("video.encoder.conv_out", 1024 * 27, 48);
        self.linear("video.quant_conv", 48, 48);
        self.linear("video.post_quant_conv", 24, 24);
        self.linear("video.decoder.x_embedder", 24, 2048);
        self.vec("video.decoder.register_tokens", 4 * 2048);
        for i in 0..36 {
            let p = format!("video.decoder.transformer_blocks.{i}");
            for j in 1..=2 {
                self.vec(&format!("{p}.norm{j}.weight"), 2048);
                self.vec(&format!("{p}.scale{j}"), 2048);
            }
            self.linear(&format!("{p}.attn.to_qkv"), 2048, 6144);
            self.linear(&format!("{p}.attn.to_out"), 2048, 2048);
            self.linear(&format!("{p}.ff.w1"), 2048, 16384);
            self.linear(&format!("{p}.ff.w2"), 8192, 2048);
        }
        self.affine("video.decoder.norm_out", 2048);
        self.linear("video.decoder.proj_out", 2048, 3072);
    }

    fn snake(&mut self, p: &str, width: u64) {
        for key in ["act.alpha", "act.beta"] {
            self.vec(&format!("{p}.{key}"), width);
        }
        for key in ["downsample.lowpass.filter", "upsample.filter"] {
            self.vec(&format!("{p}.{key}"), 12);
        }
    }
    fn audio(&mut self) {
        self.linear("audio.encoder.block.0", 7, 64);
        for (i, s) in [2, 4, 4, 5, 5].into_iter().enumerate() {
            let p = format!("audio.encoder.block.{}.block", i + 1);
            let d = 64 << i;
            for j in 0..3 {
                let b = format!("{p}.{j}.block");
                self.vec(&format!("{b}.0.alpha"), d);
                self.linear(&format!("{b}.1"), 7 * d, d);
                self.vec(&format!("{b}.2.alpha"), d);
                self.linear(&format!("{b}.3"), d, d);
            }
            self.vec(&format!("{p}.3.alpha"), d);
            self.linear(&format!("{p}.4"), d * s * 2, d * 2);
        }
        self.vec("audio.encoder.block.6.alpha", 2048);
        self.linear("audio.encoder.block.7", 2048 * 3, 2048);
        for key in ["q_bias", "v_bias", "zero_k_bias"] {
            self.vec(&format!("audio.pre_block.attn.{key}"), 2048);
        }
        self.matrix("audio.pre_block.attn.qkv", 2048, 6144);
        for (k, d) in [
            ("norm1", 2048),
            ("norm2", 32),
            ("norm3", 2048),
            ("mlp.norm", 32),
        ] {
            self.affine(&format!("audio.pre_block.{k}"), d);
        }
        for (k, a, b) in [
            ("attn.proj", 32, 32),
            ("proj", 2048, 32),
            ("mlp.w0", 32, 64),
            ("mlp.w1", 32, 64),
            ("mlp.w2", 64, 32),
        ] {
            self.linear(&format!("audio.pre_block.{k}"), a, b);
        }
        for k in ["mean_proj", "logs_proj"] {
            self.linear(&format!("audio.{k}"), 32, 32);
        }
        self.linear("audio.dec_in_proj", 32, 2048);
        self.linear("audio.decoder.conv_pre", 2048 * 7, 1024);
        for i in 0..7 {
            let d = 512 >> i;
            let k = if i < 2 { 9 } else { 4 };
            self.matrix(&format!("audio.decoder.ups.{i}.0"), 2 * d, k * d);
            self.vec(&format!("audio.decoder.ups.{i}.0.bias"), d);
            for (j, width) in [3, 7, 11].into_iter().enumerate() {
                let p = format!("audio.decoder.resblocks.{}", 3 * i + j);
                for n in 0..6 {
                    self.snake(&format!("{p}.activations.{n}"), d);
                }
                for n in 1..=2 {
                    for c in 0..3 {
                        self.linear(&format!("{p}.convs{n}.{c}"), d * width, d);
                    }
                }
            }
        }
        self.snake("audio.decoder.activation_post", 8);
        self.matrix("audio.decoder.conv_post", 56, 1);
    }
}

pub(super) fn schema(variant: Variant) -> Shapes {
    let mut s = Schema::default();
    s.text();
    s.dit(variant.name());
    s.video();
    s.audio();
    for (name, d) in [("video", 24), ("audio", 32)] {
        for key in ["latents_mean", "latents_std"] {
            s.vec(&format!("{name}.{key}"), d);
        }
    }
    s.0
}

pub(super) fn storage(name: &str, dims: &[u64], format: GGMLType) -> GGMLType {
    if dims.len() == 1 || name.starts_with("audio.") || name == "vision.pos_embed.weight" {
        return GGMLType::F32;
    }
    // Both released DiTs retain their patch, time and output projections
    // in F32. Do not extend this to the final AdaLN or context projection.
    if let Some(("fl2va" | "ref2va", suffix)) = name.split_once('.') {
        if matches!(
            suffix,
            "video_patch_proj.weight"
                | "audio_patch_proj.weight"
                | "time_embedder.proj_in.weight"
                | "time_embedder.proj_out.weight"
                | "final_layer.video_out.weight"
                | "final_layer.audio_out.weight"
        ) {
            return GGMLType::F32;
        }
    }
    // Quantized bundles share the original BF16 visual projections.
    // The positional embedding and all vectors stay F32 (handled above).
    if name.starts_with("vision.") && !matches!(format, GGMLType::F32 | GGMLType::F16) {
        return GGMLType::BF16;
    }
    let width = dims[0] as usize;
    if width.is_multiple_of(format.type_traits().0) {
        return format;
    }
    // In particular, 2688-wide AdaLN weights cannot use 256-element K blocks.
    if width.is_multiple_of(GGMLType::Q8_0.type_traits().0) {
        GGMLType::Q8_0
    } else {
        GGMLType::F32
    }
}

pub(super) fn check(
    source: &dyn TensorSource,
    name: &str,
    dims: &[u64],
    format: GGMLType,
) -> Result<GGMLType, String> {
    let expected = storage(name, dims, format);
    crate::core::tensor::require_tensor_meta(source, name, dims, &[expected])?;
    crate::core::tensor::require_tensor_data(source, name)?;
    Ok(expected)
}

use crate::compute::{linear::LinearExecutor, ComputePolicy};
use crate::core::thread_pool::ComputePool;
use std::sync::Arc;

pub(super) struct Graph<'a> {
    pub matrices: BTreeMap<String, Linear<'a>>,
    pub vectors: BTreeMap<String, Vec<f32>>,
    pub pool: Arc<ComputePool>,
    pub policy: ComputePolicy,
}

impl<'a> Graph<'a> {
    pub fn load(
        source: &'a dyn TensorSource,
        shapes: &Shapes,
        format: GGMLType,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        let mut matrices = BTreeMap::new();
        let mut vectors = BTreeMap::new();
        for (name, dims) in shapes {
            let dtype = check(source, name, dims, format)?;
            if dims.len() == 1 {
                // Linear owns ordinary projection biases. Only norms and
                // overlap-add convolutions need separate bias vectors.
                if let Some(base) = name.strip_suffix(".bias") {
                    if !base.starts_with("audio.decoder.ups.")
                        && shapes
                            .get(&format!("{base}.weight"))
                            .is_some_and(|d| d.len() == 2)
                    {
                        continue;
                    }
                }
                let values = load_float_values(source, name, dims)?;
                if values
                    .iter()
                    .any(|v| !v.is_finite() || (name.ends_with("latents_std") && *v <= 0.))
                {
                    return Err(format!("invalid values in {name}"));
                }
                vectors.insert(name.clone(), values);
                continue;
            }
            let (input, output) = (dims[0] as usize, dims[1] as usize);
            let base = name
                .strip_suffix(".weight")
                .expect("matrix in fixed schema");
            // Keep the 200+ GB F32 export mmap-backed. Bias is applied after
            // overlap-add for transposed convolutions, normally in forward_group.
            let bias = format!("{base}.bias");
            let bias = (!base.starts_with("audio.decoder.ups.") && shapes.contains_key(&bias))
                .then_some(bias.as_str());
            let linear = if dtype == GGMLType::F32 {
                let bytes = f32_tensor_bytes(source, name, dims)?;
                let weight = Weight::from_f32_bytes(bytes, input, output)
                    .ok_or_else(|| format!("invalid F32 matrix {name}"))?;
                Linear::from_weight(
                    weight,
                    bias.map(|key| load_float_values(source, key, &[output as u64]))
                        .transpose()?,
                )?
            } else {
                Linear::from_source(source, name, bias, input, output)?
            };
            if linear
                .bias()
                .is_some_and(|b| b.iter().any(|v| !v.is_finite()))
            {
                return Err(format!("nonfinite bias in {base}"));
            }
            matrices.insert(base.to_owned(), linear);
        }
        Ok(Self {
            matrices,
            vectors,
            pool,
            policy,
        })
    }

    pub fn run(&self, prefix: &str, rows: usize) -> Result<Run<'_, 'a>, String> {
        self.run_filtered(prefix, rows, |_| true)
    }
    pub fn run_filtered(
        &self,
        prefix: &str,
        rows: usize,
        include: impl Fn(&str) -> bool,
    ) -> Result<Run<'_, 'a>, String> {
        let bindings = self
            .matrices
            .range(prefix.to_owned()..)
            .take_while(|(name, _)| name.starts_with(prefix))
            .filter(|(name, _)| {
                include(name) && !matches!(name.as_str(), "text.embed_tokens" | "vision.pos_embed")
            })
            .map(|(_, l)| l.weight_only_binding())
            .collect();
        let executor = LinearExecutor::new(self.policy, bindings, rows, self.pool.clone())
            .map_err(|e| e.to_string())?;
        Ok(Run { g: self, executor })
    }
}

pub(super) struct Run<'g, 'a> {
    pub g: &'g Graph<'a>,
    executor: LinearExecutor<'g, 'a>,
}
impl Run<'_, '_> {
    pub fn enable_tiled_q8_0_weight_only(&mut self) {
        // The real-weight probes can compare both kernels in the same build.
        #[cfg(test)]
        if std::env::var_os("H3_TEST_Q8_0_ROW_KERNEL").is_some() {
            return;
        }
        self.executor.enable_tiled_q8_0_weight_only();
    }

    pub fn rows(&self) -> usize {
        self.executor.max_rows()
    }

    pub fn project(&mut self, key: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let [out] = self.group([key], x)?;
        Ok(out)
    }

    pub fn feed_forward(
        &mut self,
        first: &str,
        second: &str,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        let [up, down] = [first, second].map(|key| &self.g.matrices[key]);
        let width = up.n_in();
        if x.is_empty() || !x.len().is_multiple_of(width) {
            return Err(format!("invalid input for {first}"));
        }
        let tile = self.rows() * width;
        let mut forward = |input: &[f32]| {
            let rows = input.len() / width;
            #[cfg(feature = "vulkan")]
            if self.executor.uses_vulkan() {
                if let Some(output) =
                    Linear::try_packed_swiglu([up, down], &mut self.executor, input, rows)?
                {
                    return Ok(output);
                }
            }
            let [packed] = Linear::forward_group([up], &mut self.executor, input, rows)?;
            let gated = super::swiglu(packed, down.n_in());
            let [output] = Linear::forward_group([down], &mut self.executor, &gated, rows)?;
            Ok(output)
        };
        if x.len() <= tile {
            return forward(x);
        }
        let mut output = Vec::with_capacity(x.len() / width * down.n_out());
        for chunk in x.chunks(tile) {
            output.extend(forward(chunk)?);
        }
        Ok(output)
    }

    /// Projections with a common input share the device upload and submit.
    pub fn group<const N: usize>(
        &mut self,
        keys: [&str; N],
        x: &[f32],
    ) -> Result<[Vec<f32>; N], String> {
        let layers = keys.map(|key| &self.g.matrices[key]);
        let width = layers[0].n_in();
        if x.is_empty() || !x.len().is_multiple_of(width) {
            return Err(format!("invalid input for {}", keys[0]));
        }
        let rows = x.len() / width;
        let cap = self.rows();
        let mut run = |input: &[f32]| {
            Linear::forward_group(layers, &mut self.executor, input, input.len() / width)
                .map_err(|e| format!("{}: {e}", keys[0]))
        };
        if rows <= cap {
            return run(x);
        }
        let mut output = layers.map(|l| Vec::with_capacity(rows * l.n_out()));
        for chunk in x.chunks(cap * width) {
            for (dst, part) in output.iter_mut().zip(run(chunk)?) {
                dst.extend(part);
            }
        }
        Ok(output)
    }
    pub fn norm(&self, key: &str, x: &[f32], eps: f32) -> Result<Vec<f32>, String> {
        let weights = &self.g.vectors[&format!("{key}.weight")];
        let bias = &self.g.vectors[&format!("{key}.bias")];
        crate::ops::nn::layer_norm_rows(x, x.len() / weights.len(), Some(weights), Some(bias), eps)
    }
}
