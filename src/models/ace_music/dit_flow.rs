//! The flow model's wrapper: the packed window and the velocity.
//!
//! The upstream's `dit_model.FlowText2Music` wraps the main tower with a
//! handful of projections and two embeddings.  A window is packed as
//!
//! ```text
//! [ prompt | lyric | vocal reference | timestep | audio ]
//! ```
//!
//! and every part of it except the audio and the timestep is the same at
//! every step of the flow, so the wrapper computes those once per window
//! (`prepare_window`) and only the audio rows move (`forward`).
//!
//! The audio rows carry four features side by side -- the target latents,
//! the source latents, the mask token and the time mark -- which the
//! input projection folds into the tower's width.  The timestep token
//! carries the flow's time, and the tower's output goes back to the
//! latent width through the output projection and the flow head.

use std::sync::Arc;

use crate::core::tensor::{load_f32_tensor_flat, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{PreparedRows, Weight};

use super::dit_tower::MainTower;
use super::sampler::FlowSampler;
use super::session::load_upstream_weight;

/// The namespace of the flow model inside the package.
const FLOW_PREFIX: &str = "dit.model.";

/// The latent width the flow model works in.
pub const LATENT_CHANNELS: usize = 128;

/// The width of the music tokens' embedding.
const MUSIC_TOKEN_WIDTH: usize = 512;

/// The number of music tokens the release ships.
const MUSIC_TOKEN_COUNT: usize = 32768;

/// The width of the sinusoidal timestep embedding.
const T_EMBED_WIDTH: usize = 256;

/// The number of frames between two time marks.
const TIME_MARK_STRIDE: usize = 5;

/// The number of rows of the time marks' table.
const TIME_MARK_COUNT: usize = 4096;

/// The period of the sinusoidal timestep embedding.
const TIME_MAX_PERIOD: f64 = 10000.0;

/// The most rows a window may hold.
const MAX_WINDOW_ROWS: usize = 32768;

/// The window's parts that do not change between the flow's steps.
pub struct FlowWindow {
    /// The prompt, the lyric and the vocal reference, in that order.
    pub prefix: Vec<f32>,
    /// The source latents, the mask token and the time mark, side by side.
    pub static_tail: Vec<f32>,
    /// The music tokens' embeddings.
    pub music: Vec<f32>,
    /// The clean latents the flow starts from.
    pub source: Vec<f32>,
    /// The number of audio rows.
    pub frames: usize,
    /// The tower's width.
    pub hidden: usize,
}

impl FlowWindow {
    /// The number of rows before the audio: the prompt, the lyric, the
    /// vocal reference and the timestep token.
    pub fn audio_start(&self) -> usize {
        self.prefix.len() / self.hidden + 1
    }
}

/// The flow model: the main tower and the projections around it.
pub struct FlowModel<'a> {
    /// The tower the window runs through.
    tower: MainTower<'a>,
    /// The clean latents' projection.
    src_proj: Weight<'a>,
    src_bias: Vec<f32>,
    /// The current latents' projection.
    target_proj: Weight<'a>,
    target_bias: Vec<f32>,
    /// The caption's projection.
    prompt_proj: Weight<'a>,
    prompt_bias: Vec<f32>,
    /// The lyric's projection.
    lyric_proj: Weight<'a>,
    lyric_bias: Vec<f32>,
    /// The packed window's input projection.
    proj_in: Weight<'a>,
    proj_in_bias: Vec<f32>,
    /// The packed window's output projection.
    proj_out: Weight<'a>,
    proj_out_bias: Vec<f32>,
    /// The flow head: the tower's width to the latent width.
    flow_head: Weight<'a>,
    flow_head_bias: Vec<f32>,
    /// The timestep embedding's first layer.
    t_embed_first: Weight<'a>,
    t_embed_first_bias: Vec<f32>,
    /// The timestep embedding's second layer.
    t_embed_second: Weight<'a>,
    t_embed_second_bias: Vec<f32>,
    /// The music tokens' table.
    music_embed: Vec<f32>,
    /// The music tokens' projection.
    music_proj: Weight<'a>,
    /// The two mask tokens.
    mask_embed: Vec<f32>,
    /// The time marks' table.
    time_embed: Vec<f32>,
    /// The learned null vocal reference.
    null_token: Vec<f32>,
    /// The tower's width.
    hidden: usize,
    /// The text towers' width.
    text_width: usize,
    /// The scratch the projections share.
    prepared: PreparedRows,
    /// The package.  It is the last field so it is dropped last: the
    /// weights above are zero-copy borrows over its mapping.
    source: Arc<dyn TensorSource>,
}

impl<'a> FlowModel<'a> {
    /// Load the flow model.
    ///
    /// The tower's configuration is the language model's -- the two stacks
    /// have the same width, depth, head counts and gated-delta-net
    /// dimensions -- and the projections around it are the release's own.
    pub fn from_source(source: Arc<dyn TensorSource>) -> Result<Self, String> {
        let tower = MainTower::from_source(Arc::clone(&source))?;
        let hidden = tower.config().n_embd;
        let text_width = metadata_usize(source.as_ref(), "ace_music.dit.text_hidden")?;
        // SAFETY: the pointer is the package's inner value, which lives as
        // long as the package does, and the package is a field of this
        // struct.
        let view: &'a dyn TensorSource = unsafe { &*Arc::as_ptr(&source) };

        let src_proj = matrix(view, "src_proj.weight", LATENT_CHANNELS, hidden)?;
        let src_bias = bias(view, "src_proj.bias", hidden)?;
        let target_proj = matrix(view, "target_proj.weight", LATENT_CHANNELS, hidden)?;
        let target_bias = bias(view, "target_proj.bias", hidden)?;
        let prompt_proj = matrix(view, "prompt_proj.weight", text_width, hidden)?;
        let prompt_bias = bias(view, "prompt_proj.bias", hidden)?;
        let lyric_proj = matrix(view, "lyric_proj.weight", text_width, hidden)?;
        let lyric_bias = bias(view, "lyric_proj.bias", hidden)?;
        let proj_in = matrix(view, "proj_in.weight", 4 * hidden, hidden)?;
        let proj_in_bias = bias(view, "proj_in.bias", hidden)?;
        let proj_out = matrix(view, "proj_out.weight", hidden, hidden)?;
        let proj_out_bias = bias(view, "proj_out.bias", hidden)?;
        let flow_head = matrix(view, "flow_head.weight", hidden, LATENT_CHANNELS)?;
        let flow_head_bias = bias(view, "flow_head.bias", LATENT_CHANNELS)?;
        let t_embed_first = matrix(view, "t_embed.mlp.0.weight", T_EMBED_WIDTH, hidden)?;
        let t_embed_first_bias = bias(view, "t_embed.mlp.0.bias", hidden)?;
        let t_embed_second = matrix(view, "t_embed.mlp.2.weight", hidden, hidden)?;
        let t_embed_second_bias = bias(view, "t_embed.mlp.2.bias", hidden)?;
        let music_proj = matrix(
            view,
            "embeddings.ace_music_token_proj.weight",
            MUSIC_TOKEN_WIDTH,
            hidden,
        )?;

        let music_embed = load_f32_tensor_flat(
            view,
            &format!("{FLOW_PREFIX}embeddings.ace_music_token_embed.weight"),
            MUSIC_TOKEN_COUNT * MUSIC_TOKEN_WIDTH,
        )?;
        let mask_embed = load_f32_tensor_flat(
            view,
            &format!("{FLOW_PREFIX}embeddings.mask_embed.weight"),
            2 * hidden,
        )?;
        let time_embed = load_f32_tensor_flat(
            view,
            &format!("{FLOW_PREFIX}embeddings.time_embed.weight"),
            TIME_MARK_COUNT * hidden,
        )?;
        let null_token = load_f32_tensor_flat(
            view,
            &format!("{FLOW_PREFIX}vocal_ref_encoder.null_token"),
            hidden,
        )?;

        // The widest projection is the input one, over the four features
        // side by side.
        let prepared = PreparedRows::new(MAX_WINDOW_ROWS, 4 * hidden);
        Ok(Self {
            tower,
            src_proj,
            src_bias,
            target_proj,
            target_bias,
            prompt_proj,
            prompt_bias,
            lyric_proj,
            lyric_bias,
            proj_in,
            proj_in_bias,
            proj_out,
            proj_out_bias,
            flow_head,
            flow_head_bias,
            t_embed_first,
            t_embed_first_bias,
            t_embed_second,
            t_embed_second_bias,
            music_embed,
            music_proj,
            mask_embed,
            time_embed,
            null_token,
            hidden,
            text_width,
            prepared,
            source,
        })
    }

    /// The tower the window runs through.
    pub fn tower(&self) -> &MainTower<'a> {
        &self.tower
    }

    /// The tower's width.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The text towers' width.
    pub fn text_width(&self) -> usize {
        self.text_width
    }

    /// Compute the window's parts that do not change between the steps.
    ///
    /// `source` holds the clean latents, `chunk_mask` the mask token of
    /// every frame, `music_tokens` the music tokens and `prompt` and
    /// `lyric` the two text towers' hidden states.
    pub fn prepare_window(
        &mut self,
        source: &[f32],
        chunk_mask: &[u32],
        music_tokens: &[u32],
        prompt: &[f32],
        lyric: &[f32],
        pool: &Arc<ComputePool>,
    ) -> Result<FlowWindow, String> {
        let hidden = self.hidden;
        let frames = source.len() / LATENT_CHANNELS;
        if frames == 0 {
            return Err("the flow window needs at least one frame".into());
        }
        if source.len() % LATENT_CHANNELS != 0 {
            return Err("the flow window's latents are not a whole number of rows".into());
        }
        if chunk_mask.len() != frames || music_tokens.len() != frames {
            return Err("the flow window's rows do not match its frame count".into());
        }
        let prompt_rows = prompt.len() / self.text_width;
        let lyric_rows = lyric.len() / self.text_width;
        if prompt.len() % self.text_width != 0 || lyric.len() % self.text_width != 0 {
            return Err("the flow window's text rows are not a whole number".into());
        }

        // The clean latents, the mask token and the time mark, side by side.
        let src = project(
            &mut self.prepared,
            &self.src_proj,
            &self.src_bias,
            source,
            frames,
            LATENT_CHANNELS,
            hidden,
            pool,
        )?;
        let mut static_tail = vec![0.0f32; frames * 3 * hidden];
        for row in 0..frames {
            let target = row * 3 * hidden;
            static_tail[target..target + hidden]
                .copy_from_slice(&src[row * hidden..(row + 1) * hidden]);
            let mask = (chunk_mask[row] as usize).min(1);
            let mask_start = target + hidden;
            static_tail[mask_start..mask_start + hidden]
                .copy_from_slice(&self.mask_embed[mask * hidden..(mask + 1) * hidden]);
            // The time marks: every fifth frame carries one, the rest carry
            // the first row of the table.
            let mark = if row % TIME_MARK_STRIDE == 0 {
                ((row / TIME_MARK_STRIDE + 1) as usize).min(TIME_MARK_COUNT - 1)
            } else {
                0
            };
            let time_start = target + 2 * hidden;
            static_tail[time_start..time_start + hidden]
                .copy_from_slice(&self.time_embed[mark * hidden..(mark + 1) * hidden]);
        }

        // The music tokens' embeddings.
        let mut music = vec![0.0f32; frames * hidden];
        let mut embedded = vec![0.0f32; MUSIC_TOKEN_WIDTH];
        for row in 0..frames {
            let token = music_tokens[row] as usize;
            if token >= MUSIC_TOKEN_COUNT {
                return Err(format!("the music token {token} is out of range"));
            }
            embedded.copy_from_slice(
                &self.music_embed[token * MUSIC_TOKEN_WIDTH..(token + 1) * MUSIC_TOKEN_WIDTH],
            );
            let projected = project(
                &mut self.prepared,
                &self.music_proj,
                &[],
                &embedded,
                1,
                MUSIC_TOKEN_WIDTH,
                hidden,
                pool,
            )?;
            music[row * hidden..(row + 1) * hidden].copy_from_slice(&projected);
        }

        // The prefix: the caption, the lyric and the null vocal reference.
        let prompt_h = project(
            &mut self.prepared,
            &self.prompt_proj,
            &self.prompt_bias,
            prompt,
            prompt_rows,
            self.text_width,
            hidden,
            pool,
        )?;
        let lyric_h = project(
            &mut self.prepared,
            &self.lyric_proj,
            &self.lyric_bias,
            lyric,
            lyric_rows,
            self.text_width,
            hidden,
            pool,
        )?;
        let mut prefix = Vec::with_capacity((prompt_rows + lyric_rows + 1) * hidden);
        prefix.extend_from_slice(&prompt_h);
        prefix.extend_from_slice(&lyric_h);
        prefix.extend_from_slice(&self.null_token);

        Ok(FlowWindow {
            prefix,
            static_tail,
            music,
            source: source.to_vec(),
            frames,
            hidden,
        })
    }

    /// The velocity at one time of the flow.
    ///
    /// `value` holds the current latents, one row of `LATENT_CHANNELS`
    /// values per frame.
    pub fn forward(
        &mut self,
        window: &FlowWindow,
        value: &[f32],
        time: f32,
        pool: &Arc<ComputePool>,
    ) -> Result<Vec<f32>, String> {
        let hidden = self.hidden;
        let frames = window.frames;
        if value.len() != frames * LATENT_CHANNELS {
            return Err("the flow's latents do not match its frame count".into());
        }

        // The target latents, next to the window's static tail.
        let target = project(
            &mut self.prepared,
            &self.target_proj,
            &self.target_bias,
            value,
            frames,
            LATENT_CHANNELS,
            hidden,
            pool,
        )?;
        let mut audio_in = vec![0.0f32; frames * 4 * hidden];
        for row in 0..frames {
            let target_start = row * 4 * hidden;
            audio_in[target_start..target_start + hidden]
                .copy_from_slice(&target[row * hidden..(row + 1) * hidden]);
            let tail_start = target_start + hidden;
            audio_in[tail_start..tail_start + 3 * hidden]
                .copy_from_slice(&window.static_tail[row * 3 * hidden..(row + 1) * 3 * hidden]);
        }
        let mut audio = project(
            &mut self.prepared,
            &self.proj_in,
            &self.proj_in_bias,
            &audio_in,
            frames,
            4 * hidden,
            hidden,
            pool,
        )?;
        for row in 0..frames {
            for col in 0..hidden {
                audio[row * hidden + col] += window.music[row * hidden + col];
            }
        }

        // The timestep token.
        let time_h = self.time_embedding(time, pool)?;

        // The packed window: the prefix, the timestep and the audio.
        let prefix_rows = window.prefix.len() / hidden;
        let mut packed = Vec::with_capacity((prefix_rows + 1 + frames) * hidden);
        packed.extend_from_slice(&window.prefix);
        packed.extend_from_slice(&time_h);
        packed.extend_from_slice(&audio);
        let audio_start = prefix_rows + 1;

        // The window's parts, so a divergence can be localized.
        if let Some(path) = std::env::var_os("RMI_ACE_FLOW_WINDOW_DUMP") {
            use std::io::Write;
            let mut file = std::fs::File::create(path).unwrap();
            for block in [&window.prefix, &time_h, &audio] {
                for value in block {
                    let _ = file.write_all(&value.to_le_bytes());
                }
            }
        }

        let hidden_states =
            self.tower
                .forward(&packed, prefix_rows + 1 + frames, audio_start, pool)?;
        let audio_out = &hidden_states[audio_start * hidden..];

        let depatched = project(
            &mut self.prepared,
            &self.proj_out,
            &self.proj_out_bias,
            audio_out,
            frames,
            hidden,
            hidden,
            pool,
        )?;
        project(
            &mut self.prepared,
            &self.flow_head,
            &self.flow_head_bias,
            &depatched,
            frames,
            hidden,
            LATENT_CHANNELS,
            pool,
        )
    }

    /// The timestep's embedding.
    ///
    /// The upstream's `TimestepEmbedding`: a sinusoidal encoding of the
    /// time, then a two-layer MLP.
    fn time_embedding(&mut self, time: f32, pool: &Arc<ComputePool>) -> Result<Vec<f32>, String> {
        let hidden = self.hidden;
        let mut sinusoid = vec![0.0f32; T_EMBED_WIDTH];
        let half = T_EMBED_WIDTH / 2;
        for index in 0..half {
            let frequency = (-TIME_MAX_PERIOD.ln() * index as f64 / half as f64).exp() as f32;
            let argument = time * frequency;
            sinusoid[index] = argument.cos();
            sinusoid[half + index] = argument.sin();
        }
        let mut embedded = project(
            &mut self.prepared,
            &self.t_embed_first,
            &self.t_embed_first_bias,
            &sinusoid,
            1,
            T_EMBED_WIDTH,
            hidden,
            pool,
        )?;
        crate::ops::activation::silu_inplace(&mut embedded);
        project(
            &mut self.prepared,
            &self.t_embed_second,
            &self.t_embed_second_bias,
            &embedded,
            1,
            hidden,
            hidden,
            pool,
        )
    }
}

/// Sample one window of latents with the flow model.
///
/// `noise` is the state at `t = 1` and the result is the state at `t = 0`.
/// `reference` holds the rows a continuation keeps -- the overlap with the
/// window before it -- and `redo` says how many of them are blended back
/// instead of being replaced.
///
/// The upstream's recipe: the padded rows (the ones past the song's last
/// frame) carry the source rather than the state, the locked rows carry
/// the reference's own interpolation, and the result keeps the reference's
/// rows and blends the rest.
pub fn sample(
    model: &mut FlowModel<'_>,
    window: &FlowWindow,
    frames: usize,
    noise: &[f32],
    reference: &[f32],
    redo: usize,
    steps: usize,
    sampler: FlowSampler,
    shift: f32,
    pool: &Arc<ComputePool>,
) -> Result<Vec<f32>, String> {
    let padded = window.source.len() / LATENT_CHANNELS;
    if frames == 0 || frames > padded {
        return Err("the flow's frame count is outside its window".into());
    }
    if noise.len() != frames * LATENT_CHANNELS {
        return Err("the flow's noise does not match its frame count".into());
    }
    // The reference holds whole rows of the latent width, so its rows are
    // the frames the window keeps.
    let reference_frames = reference.len() / LATENT_CHANNELS;
    if redo > reference_frames {
        return Err("the flow cannot redo more rows than it keeps".into());
    }
    let locked = reference_frames - redo;

    // The state the flow starts at: the noise over the song's frames and
    // the source over the padded ones.
    let mut initial = vec![0.0f32; padded * LATENT_CHANNELS];
    initial[..noise.len()].copy_from_slice(noise);
    initial[noise.len()..].copy_from_slice(&window.source[noise.len()..]);

    let mut value = vec![0.0f32; padded * LATENT_CHANNELS];
    let mut predict = |x0: &[f32], eps: &[f32], time: f32| -> Vec<f32> {
        let one_minus = super::sampler::one_minus(time);
        for row in 0..padded {
            let base = row * LATENT_CHANNELS;
            if row < frames {
                for col in 0..LATENT_CHANNELS {
                    value[base + col] = one_minus * x0[base + col] + time * eps[base + col];
                }
            } else {
                value[base..base + LATENT_CHANNELS]
                    .copy_from_slice(&window.source[base..base + LATENT_CHANNELS]);
            }
        }
        // The locked rows follow the reference's own interpolation.
        for row in 0..locked {
            let base = row * LATENT_CHANNELS;
            for col in 0..LATENT_CHANNELS {
                value[base + col] = one_minus * reference[base + col] + time * noise[base + col];
            }
        }
        model
            .forward(window, &value, time, pool)
            .expect("the flow model's forward failed")
    };

    let mut result = super::sampler::flow_sample(sampler, &mut predict, &initial, steps, shift);
    result.truncate(frames * LATENT_CHANNELS);
    // The reference's rows are kept.
    result[..locked * LATENT_CHANNELS].copy_from_slice(&reference[..locked * LATENT_CHANNELS]);
    // The rows that are redone are blended back in.
    if redo > 0 {
        for row in locked..reference_frames {
            let blend = if redo == 1 {
                0.0f32
            } else {
                (row - locked) as f32 / (redo - 1) as f32
            };
            let base = row * LATENT_CHANNELS;
            for col in 0..LATENT_CHANNELS {
                result[base + col] =
                    reference[base + col] + blend * (result[base + col] - reference[base + col]);
            }
        }
    }
    Ok(result)
}

/// Apply one projection to a batch of rows.
///
/// The activations stay in float32, which is the upstream's arithmetic: the
/// release's weights are bfloat16, but the upstream multiplies them with
/// float32 activations.
fn project(
    prepared: &mut PreparedRows,
    weight: &Weight<'_>,
    bias: &[f32],
    input: &[f32],
    rows: usize,
    n_in: usize,
    n_out: usize,
    pool: &Arc<ComputePool>,
) -> Result<Vec<f32>, String> {
    prepared.prepare(input, rows, n_in, false, false)?;
    let mut output = vec![0.0f32; rows * n_out];
    prepared.matmul_group(input, [(weight, output.as_mut_slice())], pool)?;
    if !bias.is_empty() {
        for row in 0..rows {
            let base = row * n_out;
            for col in 0..n_out {
                output[base + col] += bias[col];
            }
        }
    }
    Ok(output)
}

/// Load one of the flow model's matrices.
fn matrix<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    n_in: usize,
    n_out: usize,
) -> Result<Weight<'a>, String> {
    let weight = load_upstream_weight(source, &format!("{FLOW_PREFIX}{name}"))
        .ok_or_else(|| format!("Missing {FLOW_PREFIX}{name}"))?;
    if weight.n_in != n_in || weight.n_out != n_out {
        return Err(format!(
            "Unexpected {FLOW_PREFIX}{name} shape: {}x{}",
            weight.n_in, weight.n_out
        ));
    }
    Ok(weight)
}

/// Load one of the flow model's biases.
fn bias(source: &dyn TensorSource, name: &str, len: usize) -> Result<Vec<f32>, String> {
    load_f32_tensor_flat(source, &format!("{FLOW_PREFIX}{name}"), len)
}

/// Read one unsigned metadata value.
fn metadata_usize(source: &dyn TensorSource, key: &str) -> Result<usize, String> {
    source
        .metadata(key)
        .and_then(|value| value.to_u64())
        .map(|value| value as usize)
        .ok_or_else(|| format!("Missing {key} metadata"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The time marks land every fifth frame.
    #[test]
    fn the_time_marks_are_every_fifth_frame() {
        for row in 0..20 {
            let mark = if row % TIME_MARK_STRIDE == 0 {
                (row / TIME_MARK_STRIDE + 1).min(TIME_MARK_COUNT - 1)
            } else {
                0
            };
            let expected = if row % TIME_MARK_STRIDE == 0 {
                row / TIME_MARK_STRIDE + 1
            } else {
                0
            };
            assert_eq!(mark, expected);
        }
    }
}
