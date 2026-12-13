//! Fish Audio Drama 3: FishOmni text backbone, shared MTP tower and Fish DAC.
//! Only immutable checkpoint data is shared. Every call owns fresh recurrent,
//! convolution, sampling and attention state.
mod attention;
mod backbone;
mod codec;
mod config;
#[cfg(test)]
mod tests;
mod tower;
mod weights;

use crate::compute::ComputePolicy;
use attention::{norm, Attention};
use backbone::Backbone;
use codec::Codec;
pub use config::is_model;
use config::Config;
use rand::{rngs::StdRng, SeedableRng};
use std::path::Path;
use tokenizers::Tokenizer;
use tower::{Decode, Tower};
use weights::Weights;

pub const SAMPLE_RATE: u32 = 44_100;
const MAX_PROMPT: usize = 8192;
const MAX_FRAMES: usize = 2048;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub max_frames: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            max_frames: 256,
            temperature: 0.7,
            top_k: 30,
            top_p: 0.7,
            seed: 42,
        }
    }
}
impl Options {
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=MAX_FRAMES).contains(&self.max_frames) {
            return Err("Drama 3 max_frames must be in 1..=2048".into());
        }
        if !self.temperature.is_finite() || self.temperature < 0. {
            return Err("Drama 3 temperature must be finite and non-negative".into());
        }
        if self.top_k == 0 || !(self.top_p > 0. && self.top_p <= 1.) {
            return Err("Drama 3 requires top_k >= 1 and 0 < top_p <= 1".into());
        }
        Ok(())
    }
}

pub fn validate_text(text: &str) -> Result<(), String> {
    if text.trim().is_empty() {
        return Err("Drama 3: text must not be empty".into());
    }
    for token in [
        "<|im_start|>",
        "<|im_end|>",
        "<|voice|>",
        "<|text|>",
        "<|interleave|>",
        "<|semantic:",
    ] {
        if text.contains(token) {
            return Err(format!("Drama 3: reserved structural token {token}"));
        }
    }
    for (i, _) in text.match_indices("<|speaker") {
        if !(0..16).any(|n| text[i..].starts_with(&format!("<|speaker:{n}|>"))) {
            return Err("Drama 3: use <|speaker:0|> through <|speaker:15|>".into());
        }
    }
    Ok(())
}

fn tagged(text: &str) -> String {
    if text.trim_start().starts_with("<|speaker:") {
        text.into()
    } else {
        format!("<|speaker:0|> {text}")
    }
}

#[derive(Clone, Copy)]
struct Frame {
    token: u32,
    codes: Option<[u32; 10]>,
}

struct Generator {
    tokenizer: Tokenizer,
    config: Config,
    weights: Weights,
}
impl Generator {
    fn load(dir: &Path) -> Result<Self, String> {
        let config = Config::load(dir)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("Drama 3 tokenizer.json: {e}"))?;
        for (key, id) in [("<|im_end|>".to_string(), config.eos_token_id)]
            .into_iter()
            .chain((0..4096).map(|n| {
                (
                    format!("<|semantic:{n}|>"),
                    config.semantic_start_token_id + n,
                )
            }))
        {
            if tokenizer.token_to_id(&key) != Some(id as u32) {
                return Err(format!("Drama 3 tokenizer/config mismatch for {key}"));
            }
        }
        for (key, id) in [
            ("<|im_start|>".to_owned(), 248045),
            ("<|voice|>".to_owned(), 248081),
        ]
        .into_iter()
        .chain((0..16).map(|n| (format!("<|speaker:{n}|>"), 248083 + n)))
        {
            if tokenizer.token_to_id(&key) != Some(id)
                || id as usize >= config.text_config.vocab_size
            {
                return Err(format!("Drama 3 special token mismatch: {key}"));
            }
        }
        let weights = Weights::open(dir, &config)?;
        Ok(Self {
            tokenizer,
            config,
            weights,
        })
    }

    fn append(&self, rows: &mut Vec<Frame>, s: &str) -> Result<(), String> {
        let encoded = self
            .tokenizer
            .encode(s, true)
            .map_err(|e| format!("Drama 3 tokenize: {e}"))?;
        if rows.len() + encoded.len() > MAX_PROMPT {
            return Err("Drama 3 prompt exceeds 8192 rows".into());
        }
        for &token in encoded.get_ids() {
            if token as usize >= self.config.text_config.vocab_size {
                return Err("Drama 3 token out of range".into());
            }
            rows.push(Frame { token, codes: None });
        }
        Ok(())
    }

    fn prompt(
        &self,
        text: &str,
        reference: Option<(&str, &[[u32; 10]])>,
    ) -> Result<Vec<Frame>, String> {
        validate_text(text)?;
        let mut rows = Vec::new();
        // Tokenize literals separately: merges at segment seams change IDs.
        self.append(&mut rows, "<|im_start|>system\n")?;
        if let Some((transcript, codes)) = reference {
            validate_text(transcript)?;
            self.append(
                &mut rows,
                "convert the provided text to speech reference to the following:",
            )?;
            let tagged = tagged(transcript);
            let body = tagged.trim_start();
            let ws = &tagged[..tagged.len() - body.len()];
            let (tag, rest) = body.split_once("|>").ok_or("Invalid speaker tag")?;
            let segment = format!("\n\n[Reference 1]\nText: {tag}|>{ws}{rest}\nSpeech: ");
            self.append(&mut rows, &segment)?;
            for &codes in codes {
                rows.push(Frame {
                    token: self.config.semantic_start_token_id as u32 + codes[0],
                    codes: Some(codes),
                });
            }
        } else {
            self.append(&mut rows, "convert the provided text to speech")?;
        }
        for s in [
            "<|im_end|>\n",
            "<|im_start|>user\n",
            &tagged(text),
            "<|im_end|>\n",
            "<|im_start|>assistant\n<|voice|>",
        ] {
            self.append(&mut rows, s)?;
        }
        Ok(rows)
    }

    fn generate(
        &self,
        prompt: &[Frame],
        opts: &Options,
        mut observe: impl FnMut(&[f32], &[f32]),
        mut observe_code: impl FnMut(usize, &[f32]),
    ) -> Result<Vec<[u32; 10]>, String> {
        opts.validate()?;
        let (w, c) = (&self.weights, &self.config);
        if prompt.is_empty()
            || prompt.len() + opts.max_frames > c.text_config.max_position_embeddings
        {
            return Err("Drama 3 request exceeds model context".into());
        }
        let t = &c.text_config;
        let a = &c.audio_decoder_config;
        let full = t
            .layer_types
            .iter()
            .filter(|k| k.as_str() == "full_attention")
            .count();
        let kv_width = full * t.num_key_value_heads * t.head_dim
            + (a.shared_enrichment_layers + 9) * a.n_local_heads * a.head_dim;
        let kv_bytes = (prompt.len() + opts.max_frames) as u64 * kv_width as u64 * 8;
        if kv_bytes > 2 * 1024 * 1024 * 1024 {
            return Err("Drama 3 requested KV cache exceeds 2 GiB".into());
        }
        let mut backbone = Backbone::new(c);
        let mut tower = Tower::new(c);
        let mut rows: Vec<_> = prompt.iter().map(|frame| tower::embed(w, frame)).collect();
        backbone.forward_many(w, c, &mut rows, 0);
        let mut hidden = rows.pop().unwrap();
        tower.prefill(w, c, &mut rows, prompt);
        let mut frame = *prompt.last().unwrap();
        let mut history: Vec<u32> = prompt.iter().map(|f| f.token).collect();
        let mut rng = StdRng::seed_from_u64(opts.seed);
        let mut result = Vec::new();
        for index in 0..opts.max_frames {
            let pos = prompt.len() - 1 + index;
            // Only EOS and the 4096 semantic rows can be selected.
            let mut logits = w.rows(
                "lm_head.weight",
                &hidden,
                c.eos_token_id..c.eos_token_id + 1,
            );
            logits.extend(w.rows(
                "lm_head.weight",
                &hidden,
                c.semantic_start_token_id..c.semantic_end_token_id + 1,
            ));
            observe(&hidden, &logits);
            let mut choice = tower::sample(&logits, logits.len(), opts, &mut rng)?;
            if choice == 0 {
                break;
            }
            let base = c.semantic_start_token_id as u32;
            if opts.temperature > 0.
                && opts.top_k > 1
                && history
                    .iter()
                    .rev()
                    .take(16)
                    .any(|&t| t == base + choice as u32 - 1)
            {
                let retry = Options {
                    temperature: 1.,
                    top_k: 30,
                    top_p: 0.95,
                    ..*opts
                };
                choice = tower::sample(&logits, logits.len(), &retry, &mut rng)?;
                if choice == 0 {
                    break;
                }
            }
            let mut ctx = Decode {
                weights: w,
                config: c,
                opts,
                rng: &mut rng,
            };
            let codes = tower.decode(
                &mut ctx,
                hidden,
                &frame,
                pos,
                choice as u32 - 1,
                &mut observe_code,
            )?;
            result.push(codes);
            if result.len() == opts.max_frames {
                break;
            }
            frame = Frame {
                token: base + codes[0],
                codes: Some(codes),
            };
            history.push(frame.token);
            hidden = backbone.forward(w, c, tower::embed(w, &frame), pos + 1);
        }
        if result.is_empty() {
            return Err("Drama 3 returned EOS before the first audio frame".into());
        }
        Ok(result)
    }
}

pub struct Model {
    generator: Generator,
    codec: Codec,
}
impl Model {
    pub fn load(dir: &Path) -> Result<Self, String> {
        Self::load_with_compute(dir, ComputePolicy::Cpu)
    }

    /// Hybrid execution follows the existing DAC device graph. FP8 routed
    /// experts, the recurrent state and MTP attention stay on the CPU.
    pub fn load_with_compute(dir: &Path, compute: ComputePolicy) -> Result<Self, String> {
        compute.check_build().map_err(|e| format!("Drama 3: {e}"))?;
        crate::models::arktts::validate_compute(compute)?;
        #[cfg(feature = "vulkan")]
        if compute == ComputePolicy::Vulkan {
            compute
                .context()
                .map_err(|e| format!("Drama 3 Vulkan DAC: {e}"))?;
        }
        let generator = Generator::load(dir)?;
        let codec = Codec::load_with_compute(dir, rayon::current_num_threads(), compute)?;
        Ok(Self { generator, codec })
    }
    pub fn validate_prompt(
        &self,
        text: &str,
        reference: Option<(&str, usize)>,
    ) -> Result<(), String> {
        if let Some((transcript, len)) = reference {
            if !(1..=MAX_FRAMES * 2048).contains(&len) {
                return Err("Drama 3 reference must contain 1..=4194304 samples".into());
            }
            let frames = vec![[0u32; 10]; len.div_ceil(2048)];
            self.generator.prompt(text, Some((transcript, &frames)))?;
        } else {
            self.generator.prompt(text, None)?;
        }
        Ok(())
    }
    pub fn synthesize(&self, text: &str, options: &Options) -> Result<Vec<f32>, String> {
        let rows = self.generator.prompt(text, None)?;
        self.run(&rows, options)
    }
    pub fn synthesize_with_reference(
        &self,
        text: &str,
        options: &Options,
        reference_text: &str,
        reference_samples: &[f32],
    ) -> Result<Vec<f32>, String> {
        options.validate()?;
        self.validate_prompt(text, Some((reference_text, reference_samples.len())))?;
        let codes = self.codec.encode(reference_samples)?;
        let rows = self
            .generator
            .prompt(text, Some((reference_text, &codes)))?;
        self.run(&rows, options)
    }
    fn run(&self, rows: &[Frame], opts: &Options) -> Result<Vec<f32>, String> {
        let frames = self.generator.generate(rows, opts, |_, _| {}, |_, _| {})?;
        self.codec.decode(&frames)
    }
}
