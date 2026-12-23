//! The pipeline that joins the three stages.
//!
//! The upstream's song is one chain: the language model writes a plan and
//! then the music tokens, the plan and the user's input become the two
//! conditions the diffusion transformer reads, the transformer turns the
//! tokens into audio latents, and the spectrogram decoder renders them.
//!
//! This module is that chain.  The language model's stages run with the
//! upstream's vocabulary rules (the plan may not write a music token, the
//! music stage writes nothing else), the conditions are the upstream's
//! texts, and the transformer and the decoder are the ones the earlier
//! phases landed.
//!
//! The upstream's *whole song* recipe is the one implemented here: one
//! diffusion pass over every frame of the song and one decode.  The
//! upstream's default is the streaming recipe, which cuts the song into
//! windows of 768 frames with a 256-frame overlap and denoises them one at
//! a time; that recipe is not implemented yet.

use std::sync::Arc;

use crate::compute::ComputePolicy;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{EncodeOptions, Tokenizer};
use crate::models::qwen35::build_qwen35_positions;
use crate::models::qwen35::trunk::session::HybridSession;
use crate::models::qwen35::trunk::session::HybridTrunkModel;
use crate::ops::sampling::LlamaSampler;

use super::conditions::{format_condition, Condition};
use super::decoder::{decode_stream, SpecDecoder};
use super::dit::{TextTower, TextTowerKind};
use super::dit_flow::{sample, FlowModel, LATENT_CHANNELS};
use super::noise::seeded_noise;
use super::plan::parse_plan;
use super::sampler::FlowSampler;
use super::session::AceMusicModel;
use super::speculative::{self, Drafter};
use super::stages::{self, Stage};
use super::timeline;

/// The number of music tokens one second of music carries.
pub const MUSIC_TOKEN_RATE: usize = 25;

/// The shortest song the upstream's *automatic* budget allows.
///
/// The floor is the upstream's: when the model picks the length itself, the
/// song is at least half a minute.  A length the user asks for is not
/// floored -- the upstream writes the requested length into the plan and
/// takes it from there.
pub const MIN_DURATION_SECONDS: f64 = 30.0;

/// The longest song the upstream allows.
pub const MAX_DURATION_SECONDS: f64 = 600.0;

/// The frames the DiT writes again at the end of every overlap.
///
/// The upstream's default (`acemusic/timeline.py`): the redo is 12, 16 or
/// 32 frames, and the release's own recipe is 16.
pub const REDO_FRAMES: usize = 16;

/// How many times the plan stage is drawn before the song fails.
///
/// The upstream's own limit (`acemusic/lm/stages.py`): a plan that was not
/// closed, or whose YAML does not parse, is drawn again with another seed.
pub const PLAN_ATTEMPTS: usize = 5;

/// The upstream's `contract.COT_RETRY_SEED_STRIDE`.
const COT_RETRY_SEED_STRIDE: u64 = 1_000_003;

/// How many tokens the DSpark draft proposes per round.
///
/// The draft's block holds the anchor and its masks, and every slot is a
/// proposal; the release's block size is eight.
const DRAFT_TOKENS: usize = 8;

/// How many rows the draft's scratch holds.
///
/// The verification runs the anchor and the whole draft in one forward
/// pass, so the batch is one row longer than the block.
const DRAFT_ROWS: usize = DRAFT_TOKENS + 1;

/// The seed of one attempt at the plan.
///
/// The upstream's `contract.cot_retry_seed`: every attempt draws another
/// sequence, so a plan that was not closed does not come back the same.
fn retry_seed(seed: u64, attempt: usize) -> u64 {
    seed.wrapping_add(attempt as u64 * COT_RETRY_SEED_STRIDE)
}

/// Build the pipeline's components.
///
/// The components borrow the package through `arc`, which points at the
/// package's own allocation: the weights are zero-copy borrows over the
/// mapping, and the mapping lives as long as the package does.
fn build_pipeline<'s>(source: Arc<dyn TensorSource>) -> Result<AceMusicPipeline<'s>, String> {
    // SAFETY: the pointer is the package's inner value, which lives as long
    // as the package does, and the package is a field of the pipeline.
    let view: &'s dyn TensorSource = unsafe { &*Arc::as_ptr(&source) };
    let lm = AceMusicModel::from_source(view)?;
    let flow = FlowModel::from_source(Arc::clone(&source))?;
    let prompt_tower = TextTower::from_source(Arc::clone(&source), TextTowerKind::Prompt)?;
    let lyric_tower = TextTower::from_source(Arc::clone(&source), TextTowerKind::Lyric)?;
    let decoder = SpecDecoder::from_source(view)?;
    let silence_elements = view
        .tensor_info("dit.silence_latents")
        .and_then(|info| info.checked_n_elements())
        .ok_or("Missing dit.silence_latents")? as usize;
    if silence_elements % LATENT_CHANNELS != 0 {
        return Err("The ACE-Music silence latents are not whole rows".into());
    }
    let silence_frames = silence_elements / LATENT_CHANNELS;
    let silence =
        crate::core::tensor::load_f32_tensor_flat(view, "dit.silence_latents", silence_elements)?;
    Ok(AceMusicPipeline {
        lm,
        flow,
        prompt_tower,
        lyric_tower,
        decoder,
        silence,
        silence_frames,
        source,
    })
}

/// The sampling of one stage.
///
/// The upstream's defaults (`acemusic/options.py`): the plan samples at
/// temperature one with a top-k of 30, the ABC score a little cooler, and
/// the music tokens the widest.
#[derive(Debug, Clone, Copy)]
pub struct StageSampling {
    /// The temperature.
    pub temperature: f32,
    /// The top-k.
    pub top_k: usize,
    /// The top-p.
    pub top_p: f32,
    /// The window penalty.
    pub penalty: f32,
    /// The window the penalty looks at.
    pub window: usize,
}

impl StageSampling {
    /// The plan stage's defaults.
    pub fn plan() -> Self {
        Self {
            temperature: 1.0,
            top_k: 30,
            top_p: 0.9,
            penalty: 1.0,
            window: 0,
        }
    }

    /// The ABC stage's defaults.
    pub fn abc() -> Self {
        Self {
            temperature: 0.7,
            top_k: 30,
            top_p: 0.9,
            penalty: 1.005,
            window: 100,
        }
    }

    /// The music stage's defaults.
    pub fn music() -> Self {
        Self {
            temperature: 1.0,
            top_k: 100,
            top_p: 0.95,
            penalty: 1.2,
            window: 50,
        }
    }
}

/// What the user asks for.
#[derive(Debug, Clone)]
pub struct SongRequest {
    /// The song's description.
    pub caption: String,
    /// The song's words.
    pub lyrics: String,
    /// The song's length; the plan decides when this is `None`.
    pub duration_seconds: Option<f64>,
    /// The tempo; the plan decides when this is `None`.
    pub bpm: Option<String>,
    /// The key and the mode; the plan decides when this is `None`.
    pub keyscale: Option<String>,
    /// The time signature; the plan decides when this is `None`.
    pub timesignature: Option<String>,
    /// The vocal language; the plan decides when this is `None`.
    pub language: Option<String>,
    /// The seed of the flow's noise.
    pub seed: u64,
    /// The number of the flow sampler's forward passes.
    pub steps: usize,
    /// The flow sampler.
    pub sampler: FlowSampler,
    /// Whether the song is rendered window by window.
    ///
    /// The upstream's default is the streaming recipe; the whole-song
    /// recipe renders every frame in one pass.
    pub streaming: bool,
    /// The sampling of the plan stage.
    pub plan_sampling: StageSampling,
    /// The sampling of the music stage.
    pub music_sampling: StageSampling,
    /// Whether the music stage is decoded with the DSpark draft.
    ///
    /// The draft is off by default: with the rejection sampling the
    /// tokens differ from the plain run (the distribution is the
    /// target's, the draw is not), and the speculation has to earn its
    /// keep on the measured speed.
    pub drafter: bool,
}

impl SongRequest {
    /// A request with the upstream's defaults.
    pub fn new(caption: impl Into<String>, lyrics: impl Into<String>, seed: u64) -> Self {
        Self {
            caption: caption.into(),
            lyrics: lyrics.into(),
            duration_seconds: None,
            bpm: None,
            keyscale: None,
            timesignature: None,
            language: None,
            seed,
            steps: 16,
            sampler: FlowSampler::Midpoint,
            streaming: true,
            plan_sampling: StageSampling::plan(),
            music_sampling: StageSampling::music(),
            drafter: false,
        }
    }
}

/// What the pipeline produced.
#[derive(Debug, Clone)]
pub struct Song {
    /// The plan the language model wrote.
    pub plan: String,
    /// The music tokens, as the codes the diffusion transformer reads.
    pub music_tokens: Vec<u32>,
    /// The audio latents, one row of 128 values per frame.
    pub latents: Vec<f32>,
    /// The waveform: interleaved stereo.
    pub pcm: Vec<f32>,
    /// The waveform's sample rate.
    pub sample_rate: usize,
    /// The number of latent frames.
    pub frames: usize,
}

/// The pipeline: the language model, the diffusion transformer and the
/// spectrogram decoder.
pub struct AceMusicPipeline<'a> {
    /// The looped language model.
    lm: AceMusicModel<'a>,
    /// The flow model.
    flow: FlowModel<'a>,
    /// The prompt tower: the caption's.
    prompt_tower: TextTower<'a>,
    /// The lyric tower: the lyric's.
    lyric_tower: TextTower<'a>,
    /// The spectrogram decoder.
    decoder: SpecDecoder,
    /// The silence latents: one row of the latent width per frame.
    silence: Vec<f32>,
    /// The number of silence frames.
    silence_frames: usize,
    /// The package.  It is the last field so it is dropped last: the
    /// weights above are zero-copy borrows over its mapping.
    source: Arc<dyn TensorSource>,
}

impl<'a> AceMusicPipeline<'a> {
    /// Load the pipeline's components.
    ///
    /// The weights are zero-copy borrows over the package's mapping, so the
    /// package has to outlive the pipeline; the pipeline holds it.
    pub fn from_source(source: Arc<dyn TensorSource>) -> Result<AceMusicPipeline<'static>, String> {
        let built = build_pipeline(Arc::clone(&source))?;
        // SAFETY: the components' weights are zero-copy borrows over the
        // package's mapping, and the package is a field of the pipeline, so
        // it outlives them.  The lifetimes the components carry are the ones
        // the mapping has.
        Ok(
            unsafe {
                std::mem::transmute::<AceMusicPipeline<'_>, AceMusicPipeline<'static>>(built)
            },
        )
    }

    /// The package.
    pub fn source(&self) -> &Arc<dyn TensorSource> {
        &self.source
    }

    /// The language model.
    pub fn language_model(&mut self) -> &mut AceMusicModel<'a> {
        &mut self.lm
    }

    /// Run the whole chain and render the song.
    pub fn run(
        &mut self,
        request: &SongRequest,
        tokenizer: &dyn Tokenizer,
        pool: &Arc<ComputePool>,
    ) -> Result<Song, String> {
        let (plan, music_tokens) = self.run_language_model(request, tokenizer, pool)?;
        let condition = self.condition_of(&plan, request)?;
        let (latents, pcm, frames) = if request.streaming {
            let (pcm, latents, frames) =
                self.denoise_streaming(&condition, &music_tokens, request, tokenizer, pool)?;
            (latents, pcm, frames)
        } else {
            let (latents, frames) =
                self.denoise(&condition, &music_tokens, request, tokenizer, pool)?;
            let pcm = self.render(&latents, frames, pool)?;
            (latents, pcm, frames)
        };
        Ok(Song {
            plan,
            music_tokens,
            latents,
            pcm,
            sample_rate: metadata_usize(self.source.as_ref(), "ace_music.decoder.sample_rate")
                .unwrap_or(48_000),
            frames,
        })
    }

    /// The language model's two stages: the plan and the music tokens.
    /// Run the language model's three stages: the plan, the ABC score and
    /// the music tokens.
    ///
    /// The plan comes back as its text and the music stage's tokens as
    /// their ids.
    pub fn run_language_model(
        &mut self,
        request: &SongRequest,
        tokenizer: &dyn Tokenizer,
        pool: &Arc<ComputePool>,
    ) -> Result<(String, Vec<u32>), String> {
        let capacity = self.lm.trunk().config.context_limit().min(24_576);
        self.lm.set_capacity(capacity);

        // The plan stage.
        let plan_prompt = stages::plan_prompt(&request.caption, &request.lyrics, false)?;
        let plan_ids = encode(tokenizer, &plan_prompt)?;
        // The upstream's stop sets (`acemusic/lm/contract.py`): the plan
        // ends at the closing think marker or at a control token, and the
        // music stage ends at a control token only.
        let think_end = tokenizer
            .token_id("</think>")
            .ok_or("the ACE-Music tokenizer has no </think> token")?;
        let control_stops = [
            tokenizer.eos_id().unwrap_or(u32::MAX),
            tokenizer.special_token_id("im_end").unwrap_or(u32::MAX),
        ];
        let plan_stops = [think_end, control_stops[0], control_stops[1]];
        // The plan stage.  The upstream retries it: a plan that was not
        // closed, or whose YAML does not parse, is drawn again with another
        // seed (`contract.cot_retry_seed`), up to five times.
        let mut plan = String::new();
        for attempt in 0..PLAN_ATTEMPTS {
            let ids = run_stage(
                &mut self.lm,
                pool,
                capacity,
                &plan_ids,
                Stage::Plan,
                &plan_stops,
                1024,
                &request.plan_sampling,
                retry_seed(request.seed, attempt),
                None,
            )?;
            let text = tokenizer.decode(&ids, true);
            if text.contains("</think>") && parse_plan(&text).is_ok() {
                plan = text;
                break;
            }
        }
        if plan.is_empty() {
            return Err("The ACE-Music language model did not close the plan".into());
        }
        let mut plan = plan;

        // The user's own fields stand where the plan would write them.
        let meta = parse_plan(&plan)?;
        let duration = match request.duration_seconds {
            Some(seconds) => seconds.clamp(1.0, MAX_DURATION_SECONDS),
            None => meta
                .duration
                .as_deref()
                .and_then(|value| value.parse::<f64>().ok())
                .map(|value| value.clamp(MIN_DURATION_SECONDS, MAX_DURATION_SECONDS))
                .unwrap_or(MIN_DURATION_SECONDS),
        };
        plan = apply_given_fields(plan, request);
        // The upstream's plan is the text up to and including the closing
        // think marker (`contract.extract_cot`), and that is what the music
        // stage's prompt carries.
        let plan_body = plan.trim_end().to_string();

        // The music stage.  Its prompt is the same chat prompt the plan
        // stage saw -- the upstream's `later_chat` -- with the plan and a
        // blank line where the score would be.
        let chat = stages::build_chat_prompt(&format!(
            "{}

# Reference
none
use_abc: false",
            stages::prepare_user_prompt(&request.caption, &request.lyrics)?
        ));
        let music_prompt = stages::music_prompt_without_score(&chat, &plan_body);
        let music_ids = encode(tokenizer, &music_prompt)?;
        let budget = (duration * MUSIC_TOKEN_RATE as f64).floor() as usize;
        // The DSpark draft. It is prepared once and used by the music
        // stage only: the plan and the ABC score write text, and the
        // reduced draft proposes control and music ids only.
        let drafter = if request.drafter {
            let visits = self.lm.config().plan.len();
            Some(Drafter::new(Arc::clone(&self.source), visits)?)
        } else {
            None
        };
        let music = run_stage(
            &mut self.lm,
            pool,
            capacity,
            &music_ids,
            Stage::Music,
            &control_stops,
            budget,
            &request.music_sampling,
            request.seed,
            drafter.as_ref(),
        )?;
        // The upstream's `raw_music_tokens_from_ids`: only the ids inside
        // the music block are codes; the stop ids end the stage.
        let first = self.lm.config().music_token_first;
        let mut codes = Vec::with_capacity(music.len());
        for id in music {
            if !self.lm.config().is_music_token(id) {
                if control_stops.contains(&id) {
                    continue;
                }
                return Err(format!(
                    "The ACE-Music music stage wrote the text token {id}"
                ));
            }
            codes.push(id - first);
        }
        if codes.is_empty() {
            return Err("The ACE-Music language model wrote no music tokens".into());
        }
        Ok((plan, codes))
    }

    /// The diffusion transformer: the conditions, the window and the sampler.
    ///
    /// The conditions are the ones the plan hands over, with the user's own
    /// fields standing where the plan would write them.
    pub fn condition_of(&self, plan: &str, request: &SongRequest) -> Result<Condition, String> {
        let meta = parse_plan(plan)?;
        Ok(Condition {
            caption: meta
                .caption
                .clone()
                .unwrap_or_else(|| request.caption.clone()),
            lyrics: request.lyrics.clone(),
            duration_seconds: request
                .duration_seconds
                .map(|seconds| seconds.clamp(1.0, MAX_DURATION_SECONDS))
                .or_else(|| {
                    meta.duration
                        .as_deref()
                        .and_then(|value| value.parse::<f64>().ok())
                        .map(|value| value.clamp(MIN_DURATION_SECONDS, MAX_DURATION_SECONDS))
                })
                .unwrap_or(MIN_DURATION_SECONDS),
            bpm: request.bpm.clone().or(meta.bpm.clone()),
            timesignature: request.timesignature.clone().or(meta.timesignature.clone()),
            keyscale: request.keyscale.clone().or(meta.keyscale.clone()),
            vocal_language: request.language.clone().or(meta.language.clone()),
        })
    }

    /// The audio of a song, the upstream's **streaming** way.
    ///
    /// The song is cut into windows of 768 frames with a 256-frame overlap;
    /// every window is denoised on its own -- the frames it shares with the
    /// window before are locked, and the last 16 of them are written again
    /// -- and the windows' audio is blended where they overlap.
    ///
    /// This is the upstream's default recipe (`acemusic/timeline.py` and
    /// `acemusic/backend/pytorch/dit.py`).  [`AceMusicPipeline::denoise`] is
    /// the other one, the whole-song recipe: one pass over every frame.
    pub fn denoise_streaming(
        &mut self,
        condition: &Condition,
        music_tokens: &[u32],
        request: &SongRequest,
        tokenizer: &dyn Tokenizer,
        pool: &Arc<ComputePool>,
    ) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
        let (flow, published) =
            self.stream_windows(condition, music_tokens, request, tokenizer, pool, true)?;
        Ok((published, flow.latents().to_vec(), music_tokens.len()))
    }

    /// The latents of a song, the upstream's **streaming** way, without the
    /// audio.
    ///
    /// The upstream's own DiT and decoder are separate workers: the DiT
    /// writes a window's latents and the decoder turns them into audio.  This
    /// is the DiT half on its own -- the windows, the locked rows, the redo
    /// and the overlap's reference -- which is what the streaming recipe
    /// actually decides.  The audio it would feed is
    /// [`AceMusicPipeline::denoise_streaming`]'s.
    pub fn denoise_streaming_latents(
        &mut self,
        condition: &Condition,
        music_tokens: &[u32],
        request: &SongRequest,
        tokenizer: &dyn Tokenizer,
        pool: &Arc<ComputePool>,
    ) -> Result<Vec<f32>, String> {
        let (flow, _) =
            self.stream_windows(condition, music_tokens, request, tokenizer, pool, false)?;
        Ok(flow.latents().to_vec())
    }

    /// The upstream's streaming recipe, window by window.
    ///
    /// With `decode` the windows are also turned into audio and blended
    /// where they overlap; without it only the latents are produced.  The
    /// return value is the timeline and the published audio.
    fn stream_windows(
        &mut self,
        condition: &Condition,
        music_tokens: &[u32],
        request: &SongRequest,
        tokenizer: &dyn Tokenizer,
        pool: &Arc<ComputePool>,
        decode: bool,
    ) -> Result<(timeline::Timeline, Vec<f32>), String> {
        let (caption_text, lyric_text) = format_condition(condition)?;
        let caption_ids = encode(tokenizer, &caption_text)?;
        let lyric_ids = encode(tokenizer, &lyric_text)?;
        let prompt_hidden = self.prompt_tower.encode(&caption_ids, pool)?;
        let lyric_hidden = self.lyric_tower.encode(&lyric_ids, pool)?;

        let frames = music_tokens.len();
        let shift =
            metadata_f32(self.source.as_ref(), "ace_music.dit.sampler.shift").unwrap_or(1.0);
        let forwards = match request.sampler {
            FlowSampler::Midpoint => request.steps * 2,
            FlowSampler::Ab3 => request.steps + 1,
            FlowSampler::Euler => request.steps,
        };
        // Every window of a song uses the song's seed, as the upstream does.
        let noise = seeded_noise(timeline::WINDOW_FRAMES, request.seed);

        let mut flow = timeline::Timeline::new(REDO_FRAMES);
        let mut published: Vec<f32> = Vec::new();
        // The language model has written the whole song, so every window
        // can be cut at once -- the upstream reaches the same schedule as
        // its tokens arrive.
        let closed = true;
        while let Some(window) = flow.next_window(frames, closed) {
            let window_frames = window.end - window.start;
            if window_frames > timeline::WINDOW_FRAMES {
                return Err("the ACE-Music window is longer than the upstream's".into());
            }
            // The clean latents of the window: the silence, repeated.  The
            // upstream repeats the table from its first row for every
            // window -- the window's own start does not shift it.
            let mut source = vec![0.0f32; window_frames * LATENT_CHANNELS];
            for row in 0..window_frames {
                let silence = row % self.silence_frames;
                source[row * LATENT_CHANNELS..(row + 1) * LATENT_CHANNELS].copy_from_slice(
                    &self.silence[silence * LATENT_CHANNELS..(silence + 1) * LATENT_CHANNELS],
                );
            }
            let codes = &music_tokens[window.start..window.end];
            let chunk_mask = vec![1u32; window_frames];
            let prepared = self.flow.prepare_window(
                &source,
                &chunk_mask,
                codes,
                &prompt_hidden,
                &lyric_hidden,
                pool,
            )?;
            let reference = flow.reference(&window);
            let window_noise = &noise[..window_frames * LATENT_CHANNELS];
            let latents = sample(
                &mut self.flow,
                &prepared,
                window_frames,
                window_noise,
                &reference,
                window.redo,
                forwards,
                request.sampler,
                shift,
                pool,
            )?;
            flow.accept_latents(&window, &latents)?;
            if decode {
                let pcm = self.render(&latents, window_frames, pool)?;
                let (_, audio) = flow.accept_audio(&window, &pcm)?;
                published.extend_from_slice(&audio);
            }
        }
        if decode {
            let (_, tail) = flow.finish();
            published.extend_from_slice(&tail);
        }
        Ok((flow, published))
    }

    /// The audio latents of a song: the conditions, the window and the
    /// sampler.
    pub fn denoise(
        &mut self,
        condition: &Condition,
        music_tokens: &[u32],
        request: &SongRequest,
        tokenizer: &dyn Tokenizer,
        pool: &Arc<ComputePool>,
    ) -> Result<(Vec<f32>, usize), String> {
        let (caption_text, lyric_text) = format_condition(condition)?;

        // The two text towers.
        let caption_ids = encode(tokenizer, &caption_text)?;
        let lyric_ids = encode(tokenizer, &lyric_text)?;
        let prompt_hidden = self.prompt_tower.encode(&caption_ids, pool)?;
        let lyric_hidden = self.lyric_tower.encode(&lyric_ids, pool)?;

        // The window: the clean latents, the mask and the codes.
        let frames = music_tokens.len();
        let padded = frames + frames % 2;
        let mut source = vec![0.0f32; padded * LATENT_CHANNELS];
        for row in 0..padded {
            let silence = row % self.silence_frames;
            source[row * LATENT_CHANNELS..(row + 1) * LATENT_CHANNELS].copy_from_slice(
                &self.silence[silence * LATENT_CHANNELS..(silence + 1) * LATENT_CHANNELS],
            );
        }
        // The last code is repeated over the padded row.
        let mut codes = music_tokens.to_vec();
        codes.resize(padded, *codes.last().unwrap_or(&0));
        // The chunk mask: the real frames carry one, the padded row carries
        // the other.
        let mut chunk_mask = vec![1u32; frames];
        chunk_mask.resize(padded, 0);

        let window = self.flow.prepare_window(
            &source,
            &chunk_mask,
            &codes,
            &prompt_hidden,
            &lyric_hidden,
            pool,
        )?;

        // The flow's noise: the song's seed over the whole song.
        let noise = seeded_noise(frames, request.seed);
        // The upstream's `solver.evaluations`: the request's steps count the
        // solver's intervals, and the sampler's forwards are what the engine
        // takes -- a midpoint interval spends two of them.
        let forwards = match request.sampler {
            FlowSampler::Midpoint => request.steps * 2,
            FlowSampler::Ab3 => request.steps + 1,
            FlowSampler::Euler => request.steps,
        };
        let shift =
            metadata_f32(self.source.as_ref(), "ace_music.dit.sampler.shift").unwrap_or(1.0);
        let latents = sample(
            &mut self.flow,
            &window,
            frames,
            &noise,
            &[],
            0,
            forwards,
            request.sampler,
            shift,
            pool,
        )?;
        Ok((latents, frames))
    }

    /// The spectrogram decoder: the latents become the waveform.
    ///
    /// The upstream's `iter_pcm`: the windows slide by `chunk - overlap`
    /// frames and every window but the last hands over half of its overlap
    /// to the next one, so the samples a window publishes are never
    /// rewritten.
    pub fn render(
        &self,
        latents: &[f32],
        frames: usize,
        pool: &Arc<ComputePool>,
    ) -> Result<Vec<f32>, String> {
        let chunk = crate::models::ace_music::decoder::chunk_frames(self.source.as_ref())?;
        let overlap = crate::models::ace_music::decoder::chunk_overlap(self.source.as_ref())?;
        decode_stream(&self.decoder, latents, frames, chunk, overlap, pool)
    }
}

/// Run one stage of the language model and return the ids it wrote.
///
/// `drafter` is the DSpark sidecar, and it is only used by the music
/// stage: the plan and the ABC score write text, and the reduced draft
/// proposes control and music ids only, so every proposal would be
/// rejected there.
fn run_stage(
    model: &mut AceMusicModel<'_>,
    pool: &Arc<ComputePool>,
    capacity: usize,
    prompt_ids: &[u32],
    stage: Stage,
    stops: &[u32],
    max_new: usize,
    sampling: &StageSampling,
    seed: u64,
    drafter: Option<&Drafter>,
) -> Result<Vec<u32>, String> {
    let vocabulary = model.config().vocabulary();
    let mut session = HybridSession::new_with_compute(
        model,
        capacity,
        512,
        Arc::clone(pool),
        ComputePolicy::legacy(),
    )?;
    let (positions, _) = build_qwen35_positions(prompt_ids, None, &[])?;
    let mut sampler = LlamaSampler::new(sampling.top_k, sampling.top_p);
    // The seed is the history's first entry, so a retry with another seed
    // draws another sequence -- the upstream's `contract.cot_retry_seed`.
    sampler.prime(&[seed as u32, (seed >> 32) as u32]);
    sampler.prime(prompt_ids);
    let mut history: Vec<u32> = Vec::new();
    let mut written: Vec<u32> = Vec::new();
    let mut position = prompt_ids.len();

    // The DSpark draft. The capture holds the draft's taps: the loop's
    // logical visits.
    let mut draft = match drafter {
        Some(drafter) if stage == Stage::Music => {
            session.dspark_set_capture(drafter.taps())?;
            let embedding = drafter.embedding()?;
            let mut draft = drafter.session(embedding, pool.n_threads(), capacity, DRAFT_ROWS)?;
            // The rejection sampling needs the draft's proposals to be
            // draws from its own distribution; the greedy acceptance does
            // not, and the greedy draft is llama.cpp's.
            draft.set_sample_drafts(sampling.temperature > 0.0, seed);
            Some(draft)
        }
        _ => None,
    };

    // The prompt is the draft's context: its block attends over the
    // committed positions.  The prefill runs in chunks the draft's
    // scratch holds, because the capture's rows and the draft's own rows
    // have to line up.
    let mut logits = Vec::new();
    match draft.as_mut() {
        Some(draft) => {
            for (index, chunk) in prompt_ids.chunks(DRAFT_ROWS).enumerate() {
                let start = index * DRAFT_ROWS;
                let end = start + chunk.len();
                let chunk_positions = positions[start..end].to_vec();
                logits = session.step_with_tokens(chunk, &chunk_positions)?;
                let flat: Vec<usize> = chunk_positions.iter().map(|position| position[0]).collect();
                session.dspark_inject(draft, chunk.len(), &flat)?;
            }
        }
        None => {
            logits = session.step_with_tokens(prompt_ids, &positions)?;
        }
    }

    // The anchor the previous round sampled, if there was one.
    let mut pending: Option<u32> = None;
    while written.len() < max_new {
        let id = match pending.take() {
            Some(id) => id,
            None => {
                let mut row = logits.clone();
                mask_stage(&mut row, stage, stops, &vocabulary);
                apply_window_penalty(&mut row, &history, sampling.window, sampling.penalty);
                sampler.sample(&mut row, sampling.temperature, 1.0)
            }
        };
        // The upstream appends the token before it checks the stop, so the
        // plan's closing marker is part of the plan it wrote.
        written.push(id);
        history.push(id);
        if stops.contains(&id) {
            break;
        }
        if std::env::var_os("RMI_ACE_STAGE_TRACE").is_some() {
            eprintln!("[ace-music] stage {stage:?} wrote {id}");
        }
        let Some(draft) = draft.as_mut() else {
            logits = session.step_with_tokens(&[id], &[[position, position, position, 0]])?;
            position += 1;
            continue;
        };

        // The speculative round: the draft proposes the tokens after the
        // anchor and the target verifies them in one forward pass.
        let step = {
            // The round sees the history the accepted drafts build up: the
            // window penalty looks at the tokens the stage has written.
            let mut round_history = history.clone();
            let mut accept =
                |row: &mut Vec<f32>, proposal: Option<u32>, distribution: Option<&[f32]>| {
                    mask_stage(row, stage, stops, &vocabulary);
                    apply_window_penalty(row, &round_history, sampling.window, sampling.penalty);
                    // The greedy acceptance compares the draft's token with the
                    // token the target would write.  The rejection sampling
                    // weighs the proposal against the target's distribution:
                    // it accepts it with the probability `min(1, p(x) / q(x))`
                    // and draws the replacement from `norm((p - q)+)`, so the
                    // committed token is the target's own draw.
                    match (proposal, distribution) {
                        (Some(proposal), Some(distribution)) if sampling.temperature > 0.0 => {
                            let p = speculative::target_distribution(
                                row,
                                sampling.temperature,
                                sampling.top_k,
                                sampling.top_p,
                            );
                            let q = |id: u32| distribution.get(id as usize).copied().unwrap_or(0.0);
                            let (token, accepted) = speculative::rejection_sample(
                                &p,
                                &q,
                                proposal,
                                sampler.rng(sampling.temperature),
                            );
                            sampler.commit(token);
                            if accepted {
                                round_history.push(token);
                            }
                            speculative::Decision { token, accepted }
                        }
                        _ => {
                            let token = sampler.sample(row, sampling.temperature, 1.0);
                            let accepted = proposal == Some(token);
                            if accepted {
                                round_history.push(token);
                            }
                            speculative::Decision { token, accepted }
                        }
                    }
                };
            speculative::speculative_step(
                &mut session,
                draft,
                id,
                position,
                DRAFT_TOKENS,
                pool,
                &mut accept,
            )?
        };
        // The accepted drafts are the target's own tokens.
        let mut stop = false;
        for &token in &step.tokens[1..] {
            written.push(token);
            history.push(token);
            if std::env::var_os("RMI_ACE_STAGE_TRACE").is_some() {
                eprintln!("[ace-music] stage {stage:?} wrote {token} (drafted)");
            }
            if stops.contains(&token) {
                stop = true;
                break;
            }
        }
        position += step.tokens.len();
        if stop {
            break;
        }
        pending = Some(step.next);
    }
    Ok(written)
}

/// The stage's vocabulary rule.
///
/// The upstream masks the logits before it samples
/// (`acemusic/lm/contract.py`): the plan may not write a music token, the
/// ABC score writes text only, and the music stage writes music tokens and
/// nothing else.
fn mask_stage(
    logits: &mut [f32],
    stage: Stage,
    stops: &[u32],
    vocabulary: &stages::StageVocabulary,
) {
    match stage {
        Stage::Plan => {
            for id in vocabulary.music_first..=vocabulary.music_last {
                if let Some(value) = logits.get_mut(id as usize) {
                    *value = f32::NEG_INFINITY;
                }
            }
        }
        Stage::Abc => {
            for value in logits.iter_mut().skip(vocabulary.text_limit as usize) {
                *value = f32::NEG_INFINITY;
            }
        }
        Stage::Music => {
            for (id, value) in logits.iter_mut().enumerate() {
                let allowed = vocabulary.is_music_token(id as u32) || stops.contains(&(id as u32));
                if !allowed {
                    *value = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// The upstream's window penalty.
///
/// Every token among the stage's last `window` tokens has its logit moved
/// away from zero by its own count in that window: a negative logit is
/// multiplied by `penalty^count` and a positive one divided by it.
fn apply_window_penalty(logits: &mut [f32], history: &[u32], window: usize, penalty: f32) {
    if window == 0 || penalty == 1.0 || history.is_empty() {
        return;
    }
    let start = history.len().saturating_sub(window);
    let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for id in &history[start..] {
        *counts.entry(*id).or_insert(0) += 1;
    }
    for (id, count) in counts {
        let Some(value) = logits.get_mut(id as usize) else {
            continue;
        };
        let factor = penalty.powi(count as i32);
        *value = if *value < 0.0 {
            *value * factor
        } else {
            *value / factor
        };
    }
}

/// The user's own fields stand where the plan would write them.
///
/// The upstream forces the field into the plan and lets the model write the
/// rest of the plan from there; the engine writes the field into the plan
/// it got.  The condition is the same either way.
fn apply_given_fields(plan: String, request: &SongRequest) -> String {
    let mut plan = plan;
    // The requested length, the way the upstream writes it into the plan:
    // `format(min(duration, 600), ".15g")`.
    let duration = request
        .duration_seconds
        .map(|seconds| format_g15(seconds.min(MAX_DURATION_SECONDS)));
    for (key, value) in [
        ("bpm", request.bpm.as_deref()),
        ("timesignature", request.timesignature.as_deref()),
        ("keyscale", request.keyscale.as_deref()),
        ("language", request.language.as_deref()),
        ("duration", duration.as_deref()),
    ] {
        let Some(value) = value else { continue };
        if let Some(written) = plan_field(&plan, key) {
            if written == value {
                continue;
            }
            plan = replace_plan_field(&plan, key, value);
        } else {
            plan = format!("{plan}{key}: {value}\n");
        }
    }
    plan
}

/// A number the way Python's `format(value, ".15g")` prints it.
///
/// The upstream writes the requested length into the plan with that format,
/// so `30` is `30` and not `30.0`.
fn format_g15(value: f64) -> String {
    let text = format!("{value:.15e}");
    // The exponent form carries 16 significant digits; the general form
    // drops the trailing zeros the way Python does.
    let mut digits = String::new();
    let mut exponent = 0i32;
    for (index, character) in text.chars().enumerate() {
        match character {
            'e' => {
                exponent = text[index + 1..].parse::<i32>().unwrap_or(0);
                break;
            }
            '-' | '+' | '.' => {}
            _ => digits.push(character),
        }
    }
    let significant = digits.trim_end_matches('0');
    let significant = if significant.is_empty() {
        "0"
    } else {
        significant
    };
    if exponent == 0 {
        return significant.to_string();
    }
    // The number of digits before the decimal point.
    let point = exponent + 1;
    if point > 0 && (point as usize) >= significant.len() {
        let mut out = significant.to_string();
        out.push_str(&"0".repeat(point as usize - significant.len()));
        return out;
    }
    if point <= 0 {
        return format!(
            "0.{:0>width$}",
            significant,
            width = (-point) as usize + significant.len()
        );
    }
    let (whole, fraction) = significant.split_at(point as usize);
    format!("{whole}.{fraction}")
}

/// The value the plan writes for a field.
fn plan_field(plan: &str, key: &str) -> Option<String> {
    plan.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if name.trim() == key {
            Some(value.trim().to_string())
        } else {
            None
        }
    })
}

/// Write a field's value into the plan.
fn replace_plan_field(plan: &str, key: &str, value: &str) -> String {
    let mut out = String::with_capacity(plan.len() + value.len());
    for line in plan.lines() {
        let replaced = match line.split_once(':') {
            Some((name, _)) if name.trim() == key => format!("{key}: {value}"),
            _ => line.to_string(),
        };
        out.push_str(&replaced);
        out.push('\n');
    }
    out
}

/// Encode a text the way the towers do: no special tokens of their own, but
/// the special tokens in the text are the special tokens.
fn encode(tokenizer: &dyn Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    Ok(tokenizer.encode(
        text,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    ))
}

/// Read one unsigned metadata value.
fn metadata_usize(source: &dyn TensorSource, key: &str) -> Result<usize, String> {
    source
        .metadata(key)
        .and_then(|value| value.to_u64())
        .map(|value| value as usize)
        .ok_or_else(|| format!("Missing {key} metadata"))
}

/// Read one float metadata value.
fn metadata_f32(source: &dyn TensorSource, key: &str) -> Option<f32> {
    source
        .metadata(key)
        .and_then(|value| value.to_f64())
        .map(|value| value as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ace_music::stages::StageVocabulary;

    fn vocabulary() -> StageVocabulary {
        StageVocabulary {
            music_first: 248077,
            music_last: 280844,
            text_limit: 248044,
        }
    }

    #[test]
    fn the_plan_stage_may_not_write_a_music_token() {
        let mut logits = vec![0.0f32; 280845];
        logits[248077] = 10.0;
        mask_stage(&mut logits, Stage::Plan, &[], &vocabulary());
        assert_eq!(logits[248077], f32::NEG_INFINITY);
        assert_eq!(logits[248076], 0.0);
    }

    #[test]
    fn the_abc_stage_writes_text_only() {
        let mut logits = vec![0.0f32; 280845];
        logits[248044] = 10.0;
        mask_stage(&mut logits, Stage::Abc, &[], &vocabulary());
        assert_eq!(logits[248044], f32::NEG_INFINITY);
        assert_eq!(logits[248043], 0.0);
    }

    #[test]
    fn the_music_stage_writes_music_tokens_only() {
        let mut logits = vec![0.0f32; 280845];
        logits[248077] = 10.0;
        logits[42] = 20.0;
        mask_stage(&mut logits, Stage::Music, &[248044], &vocabulary());
        assert_eq!(logits[248077], 10.0);
        assert_eq!(logits[42], f32::NEG_INFINITY);
        // The stop ids stay.
        assert_eq!(logits[248044], 0.0);
    }

    #[test]
    fn the_window_penalty_moves_the_logits_away_from_zero() {
        // Two of the same token in the window.
        let mut logits = vec![0.0f32; 8];
        logits[3] = 2.0;
        logits[5] = -2.0;
        apply_window_penalty(&mut logits, &[3, 3, 5], 3, 1.2);
        // A positive logit is divided by the factor.
        assert!((logits[3] - 2.0 / 1.44).abs() < 1e-6, "{}", logits[3]);
        // A negative one is multiplied by it.
        assert!((logits[5] + 2.0 * 1.2).abs() < 1e-6, "{}", logits[5]);
    }

    #[test]
    fn the_window_penalty_counts_the_window_only() {
        let mut logits = vec![0.0f32; 8];
        logits[3] = 2.0;
        // The token is outside the window.
        apply_window_penalty(&mut logits, &[3, 3, 3], 1, 1.2);
        assert!((logits[3] - 2.0 / 1.2).abs() < 1e-6, "{}", logits[3]);
    }

    #[test]
    fn the_given_fields_stand_in_the_plan() {
        let request = SongRequest {
            bpm: Some("120".into()),
            keyscale: Some("C major".into()),
            ..SongRequest::new("a song", "", 42)
        };
        let plan = apply_given_fields(
            "<think>\nbpm: 100\ncaption: a song\nkeyscale: G major\n</think>".into(),
            &request,
        );
        assert!(plan.contains("bpm: 120"), "{plan}");
        assert!(plan.contains("keyscale: C major"), "{plan}");
        assert!(plan.contains("caption: a song"), "{plan}");
    }

    #[test]
    fn the_given_fields_are_added_when_the_plan_has_none() {
        let request = SongRequest {
            timesignature: Some("4/4".into()),
            ..SongRequest::new("a song", "", 42)
        };
        let plan = apply_given_fields(
            "<think>\nbpm: 100\ncaption: a song\n</think>".into(),
            &request,
        );
        assert!(plan.contains("timesignature: 4/4"), "{plan}");
    }
}
