//! Cohere Transcribe 2 word timestamps.
//!
//! The checkpoint ships two heads that read the encoder's own states: a CTC
//! head over the block 8 output, whose frames are 80 ms apart, and a word
//! boundary head over the block 24 (18 in the nano profile) output plus the
//! log-mel features, whose frames are 10 ms apart.
//!
//! The alignment follows the upstream processor: the transcript is split at
//! the word-start marker, every word is encoded with the alignment
//! tokenizer's vocabulary, and the labels are force-aligned on the CTC
//! head's frames. The word boundary head then places the word starts and
//! ends on the spectrogram frames.

use super::linear::{LinearSet, LinearSpec};
use crate::compute::ComputePolicy;
use crate::core::tensor::{load_f32_tensor, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::activation::gelu_erf_inplace;
use crate::ops::dot::dot_f32;
use std::sync::Arc;

/// Rows per device batch for the two projections of the heads.
const MAX_ROWS: usize = 256;

/// The CTC head, the only projection of the word timestamp head.
const CTC_HEAD: usize = 0;
/// The encoder projection of the word boundary head.
const BOUNDARY_PROJECTION: usize = 1;

/// The languages whose transcripts are timed token by token.
const NO_SPACE_LANGUAGES: &[&str] = &["ja", "zh"];

/// The contract of the two alignment heads.
#[derive(Debug, Clone)]
pub(crate) struct AlignmentConfig {
    pub(crate) word_timestamp_layer: usize,
    pub(crate) word_boundary_layer: usize,
    pub(crate) vocab_size: usize,
    pub(crate) hidden_size: usize,
    pub(crate) kernel_size: usize,
    pub(crate) dilations: Vec<usize>,
    pub(crate) blank_id: u32,
    pub(crate) boundary_window_frames: usize,
    pub(crate) boundary_penalty: f64,
    pub(crate) boundary_min_duration_frames: usize,
    pub(crate) subsampling_factor: usize,
}

/// The time of one word, in seconds from the start of the audio.
#[derive(Debug, Clone)]
pub struct WordTiming {
    pub text: String,
    pub start: f32,
    pub end: f32,
}

/// The result of aligning one transcript.
#[derive(Debug, Clone, Default)]
pub(crate) struct Alignment {
    pub(crate) words: Vec<WordTiming>,
    /// The words without CTC labels, such as punctuation only.
    pub(crate) unaligned: Vec<String>,
    /// Why the alignment is partial, if it is.
    pub(crate) error: Option<String>,
}

/// A 1x1 or dilated convolution over time-major frames.
struct Conv1d {
    /// `[kernel][out][in]`, the PyTorch order rearranged for the dot product.
    weight: Vec<f32>,
    bias: Vec<f32>,
    channels_in: usize,
    channels_out: usize,
    kernel: usize,
    dilation: usize,
    padding: usize,
}

impl Conv1d {
    fn load(
        source: &dyn TensorSource,
        name: &str,
        channels_in: usize,
        channels_out: usize,
        kernel: usize,
        dilation: usize,
        padding: usize,
    ) -> Result<Self, String> {
        // GGUF reverses the source `[out, in, k]` shape but keeps the raw
        // PyTorch order, so the payload is read as it is.
        let dims = [kernel as u64, channels_in as u64, channels_out as u64];
        let raw = load_f32_tensor(source, &format!("{name}.weight"), &dims)?;
        let mut weight = vec![0.0f32; raw.len()];
        for out in 0..channels_out {
            for input in 0..channels_in {
                for tap in 0..kernel {
                    weight[(tap * channels_out + out) * channels_in + input] =
                        raw[(out * channels_in + input) * kernel + tap];
                }
            }
        }
        let bias = load_f32_tensor(source, &format!("{name}.bias"), &[channels_out as u64])?;
        Ok(Self {
            weight,
            bias,
            channels_in,
            channels_out,
            kernel,
            dilation,
            padding,
        })
    }

    /// `input` is `[frames, channels_in]`, the output `[frames, channels_out]`.
    fn forward(&self, input: &[f32], frames: usize) -> Vec<f32> {
        let mut output = vec![0.0f32; frames * self.channels_out];
        for frame in 0..frames {
            for out in 0..self.channels_out {
                let mut sum = self.bias[out];
                for tap in 0..self.kernel {
                    let index = frame as isize + tap as isize * self.dilation as isize
                        - self.padding as isize;
                    if index < 0 || index >= frames as isize {
                        continue;
                    }
                    let row = &input[index as usize * self.channels_in..][..self.channels_in];
                    let kernel = &self.weight[(tap * self.channels_out + out) * self.channels_in..]
                        [..self.channels_in];
                    sum += dot_f32(kernel, row, self.channels_in);
                }
                output[frame * self.channels_out + out] = sum;
            }
        }
        output
    }
}

/// One residual block of the word boundary head.
struct BoundaryBlock {
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    conv: Conv1d,
    pointwise: Conv1d,
}

/// The word boundary head: the encoder states and the mel features of one
/// spectrogram frame, projected to the width of the head.
struct BoundaryHead {
    /// The learned embedding of every subframe of an encoder frame.
    subframe: Vec<f32>,
    mel: Conv1d,
    blocks: Vec<BoundaryBlock>,
    classifier: Conv1d,
}

/// The two alignment heads of the checkpoint.
pub(crate) struct AlignmentHeads {
    config: AlignmentConfig,
    linear: LinearSet,
    ctc_bias: Vec<f32>,
    projection_bias: Vec<f32>,
    boundary: BoundaryHead,
}

impl AlignmentHeads {
    pub(crate) fn load(
        source: &dyn TensorSource,
        config: AlignmentConfig,
        encoder_width: usize,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let mut specs = Vec::new();
        push(
            &mut specs,
            LinearSpec::new("align.ts.head.weight", encoder_width, config.vocab_size),
        );
        push(
            &mut specs,
            LinearSpec::new("align.bnd.proj.weight", encoder_width, config.hidden_size),
        );
        let ctc_bias = load_f32_tensor(source, "align.ts.head.bias", &[config.vocab_size as u64])?;
        let projection_bias =
            load_f32_tensor(source, "align.bnd.proj.bias", &[config.hidden_size as u64])?;
        let subframe = load_f32_tensor(
            source,
            "align.bnd.sub",
            &[config.hidden_size as u64, config.subsampling_factor as u64],
        )?;
        let mut blocks = Vec::with_capacity(config.dilations.len());
        for (index, &dilation) in config.dilations.iter().enumerate() {
            let prefix = format!("align.bnd.blk.{index}");
            let norm_weight = load_f32_tensor(
                source,
                &format!("{prefix}.norm.weight"),
                &[config.hidden_size as u64],
            )?;
            let norm_bias = load_f32_tensor(
                source,
                &format!("{prefix}.norm.bias"),
                &[config.hidden_size as u64],
            )?;
            let conv = Conv1d::load(
                source,
                &format!("{prefix}.conv"),
                config.hidden_size,
                config.hidden_size,
                config.kernel_size,
                dilation,
                dilation * (config.kernel_size / 2),
            )?;
            let pointwise = Conv1d::load(
                source,
                &format!("{prefix}.pw"),
                config.hidden_size,
                config.hidden_size,
                1,
                1,
                0,
            )?;
            blocks.push(BoundaryBlock {
                norm_weight,
                norm_bias,
                conv,
                pointwise,
            });
        }
        let boundary = BoundaryHead {
            subframe,
            mel: Conv1d::load(
                source,
                "align.bnd.mel",
                super::mel::N_MELS,
                config.hidden_size,
                config.kernel_size,
                1,
                config.kernel_size / 2,
            )?,
            blocks,
            classifier: Conv1d::load(source, "align.bnd.out", config.hidden_size, 2, 1, 1, 0)?,
        };
        let linear = LinearSet::load(source, &specs, policy, pool, MAX_ROWS)?;
        Ok(Self {
            config,
            linear,
            ctc_bias,
            projection_bias,
            boundary,
        })
    }

    pub(crate) fn config(&self) -> &AlignmentConfig {
        &self.config
    }

    /// The CTC head's logits, one row per encoder frame.
    pub(crate) fn word_timestamp_logits(
        &self,
        hidden: &[f32],
        frames: usize,
    ) -> Result<Vec<f32>, String> {
        let mut logits = self.linear.run(CTC_HEAD, hidden, frames)?;
        for row in 0..frames {
            let offset = row * self.config.vocab_size;
            for (value, bias) in logits[offset..offset + self.config.vocab_size]
                .iter_mut()
                .zip(&self.ctc_bias)
            {
                *value += bias;
            }
        }
        Ok(logits)
    }

    /// The word boundary head's logits, one row per spectrogram frame.
    pub(crate) fn word_boundary_logits(
        &self,
        hidden: &[f32],
        encoder_frames: usize,
        mel: &[f32],
        mel_frames: usize,
    ) -> Result<Vec<f32>, String> {
        let width = self.config.hidden_size;
        let factor = self.config.subsampling_factor;
        let mut states = self
            .linear
            .run(BOUNDARY_PROJECTION, hidden, encoder_frames)?;
        for row in 0..encoder_frames {
            for (value, bias) in states[row * width..(row + 1) * width]
                .iter_mut()
                .zip(&self.projection_bias)
            {
                *value += bias;
            }
        }
        // Every encoder frame covers `factor` spectrogram frames; the head
        // reads the learned embedding of each of them.
        let mut expanded = vec![0.0f32; mel_frames * width];
        for frame in 0..encoder_frames {
            for sub in 0..factor {
                let target = frame * factor + sub;
                if target >= mel_frames {
                    break;
                }
                for channel in 0..width {
                    expanded[target * width + channel] = states[frame * width + channel]
                        + self.boundary.subframe[sub * width + channel];
                }
            }
        }
        let mel_states = self.boundary.mel.forward(mel, mel_frames);
        for (value, mel_value) in expanded.iter_mut().zip(&mel_states) {
            *value += mel_value;
        }
        for block in &self.boundary.blocks {
            let normed = group_norm(
                &expanded,
                mel_frames,
                width,
                &block.norm_weight,
                &block.norm_bias,
            );
            let mut convolved = block.conv.forward(&normed, mel_frames);
            gelu_erf_inplace(&mut convolved);
            let pointwise = block.pointwise.forward(&convolved, mel_frames);
            for (value, point) in expanded.iter_mut().zip(&pointwise) {
                *value += point;
            }
        }
        Ok(self.boundary.classifier.forward(&expanded, mel_frames))
    }
}

fn push(specs: &mut Vec<LinearSpec>, spec: LinearSpec) -> usize {
    let index = specs.len();
    specs.push(spec);
    index
}

/// The upstream `GroupNorm` with one group: the statistics are over every
/// channel and every frame.
fn group_norm(
    input: &[f32],
    frames: usize,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let count = (frames * channels) as f64;
    let mut mean = 0.0f64;
    for value in input.iter() {
        mean += f64::from(*value);
    }
    mean /= count;
    let mut variance = 0.0f64;
    for value in input.iter() {
        let centered = f64::from(*value) - mean;
        variance += centered * centered;
    }
    variance /= count;
    let scale = 1.0 / (variance + 1e-5).sqrt();
    let mut output = vec![0.0f32; input.len()];
    for frame in 0..frames {
        for channel in 0..channels {
            let index = frame * channels + channel;
            let normalized = (f64::from(input[index]) - mean) * scale;
            output[index] =
                (normalized * f64::from(weight[channel]) + f64::from(bias[channel])) as f32;
        }
    }
    output
}

/// The words of a transcript and their CTC labels.
pub(crate) struct WordLabels {
    pub(crate) text: String,
    pub(crate) labels: Vec<u32>,
}

/// Whether the transcript is timed token by token rather than word by word.
fn times_tokens(language: Option<&str>, text: &str) -> bool {
    if let Some(language) = language {
        return NO_SPACE_LANGUAGES.contains(&language);
    }
    super::is_chinese_or_japanese_script(text)
}

/// The words of `text` to time, with the CTC labels of every word.
///
/// The upstream splits the normalized text at the word-start marker, or the
/// tokens of the text itself for the languages written without spaces.
fn word_labels(
    text: &str,
    no_space: bool,
    tokenizer: &tokenizers::Tokenizer,
    alignment_tokenizer: &tokenizers::Tokenizer,
    blank_id: u32,
) -> Result<Vec<WordLabels>, String> {
    let mut words = Vec::new();
    if no_space {
        let encoding = tokenizer
            .encode(text, false)
            .map_err(|error| format!("Cohere ASR v2 tokenizer failed: {error}"))?;
        let decoder = tokenizer
            .get_decoder()
            .ok_or("Cohere ASR v2 tokenizer has no decoder")?;
        for token in encoding.get_tokens() {
            words.push(decode_token(decoder, token));
        }
    } else {
        let normalizer = tokenizer
            .get_normalizer()
            .ok_or("Cohere ASR v2 tokenizer has no normalizer")?;
        use tokenizers::Normalizer;
        let mut normalized = tokenizers::NormalizedString::from(text);
        normalizer
            .normalize(&mut normalized)
            .map_err(|error| format!("Cohere ASR v2 tokenizer normalization failed: {error}"))?;
        let normalized = normalized.get().to_string();
        let decoder = tokenizer
            .get_decoder()
            .ok_or("Cohere ASR v2 tokenizer has no decoder")?;
        use tokenizers::Decoder;
        for word in split_at_word_start(&normalized) {
            let text = decoder
                .decode(vec![word.clone()])
                .map_err(|error| format!("Cohere ASR v2 tokenizer decode failed: {error}"))?;
            words.push(text);
        }
    }
    let mut result = Vec::with_capacity(words.len());
    for word in words {
        let labels = ctc_labels(&word, alignment_tokenizer, blank_id)?;
        result.push(WordLabels { text: word, labels });
    }
    Ok(result)
}

/// The text of one token of the transcript.
///
/// The upstream decodes every token on its own, so a byte of a character
/// outside the basic plane becomes the replacement character on its own.
fn decode_token(decoder: &dyn tokenizers::tokenizer::Decoder, token: &str) -> String {
    if let Some(hex) = token
        .strip_prefix("<0x")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        if let Ok(byte) = u8::from_str_radix(hex, 16) {
            return match std::str::from_utf8(&[byte]) {
                Ok(text) => text.to_string(),
                Err(_) => "\u{FFFD}".to_string(),
            };
        }
    }
    decoder
        .decode(vec![token.to_string()])
        .unwrap_or_else(|_| token.to_string())
}

/// The words of the normalized text, split at the word-start marker.
///
/// The upstream splits with a `Metaspace` pre-tokenizer whose replacement is
/// the word-start marker: every word keeps the marker that starts it.
fn split_at_word_start(normalized: &str) -> Vec<String> {
    const WORD_START: char = '\u{2581}';
    let mut words = Vec::new();
    let mut current = String::new();
    for character in normalized.chars() {
        if character == WORD_START && !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
        current.push(character);
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// The CTC labels of one word: its NFKC case folded text, encoded with the
/// alignment tokenizer, without the word-start marker.
fn ctc_labels(
    word: &str,
    alignment_tokenizer: &tokenizers::Tokenizer,
    blank_id: u32,
) -> Result<Vec<u32>, String> {
    let folded = nfkc_casefold(word);
    let encoding = alignment_tokenizer
        .encode(folded, false)
        .map_err(|error| format!("Cohere ASR v2 alignment tokenizer failed: {error}"))?;
    Ok(encoding
        .get_ids()
        .iter()
        .copied()
        .filter(|id| *id != blank_id)
        .collect())
}

/// NFKC and case folding, as the CTC head was trained on.
///
/// Python's `str.casefold` folds a few characters further than a lower
/// case: the German sharp s and the Greek final sigma among them.
fn nfkc_casefold(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    let normalized: String = text.nfkc().collect();
    let mut folded = String::with_capacity(normalized.len());
    for character in normalized.chars() {
        match character {
            '\u{00DF}' | '\u{1E9E}' => folded.push_str("ss"),
            '\u{03C2}' => folded.push('\u{03C3}'),
            '\u{03D0}' => folded.push('\u{03B2}'),
            '\u{03D1}' => folded.push('\u{03B8}'),
            '\u{03D5}' => folded.push('\u{03C6}'),
            '\u{03D6}' => folded.push('\u{03C0}'),
            '\u{03F0}' => folded.push('\u{03BA}'),
            '\u{03F1}' => folded.push('\u{03C1}'),
            '\u{03F5}' => folded.push('\u{03B5}'),
            other => folded.extend(other.to_lowercase()),
        }
    }
    // The last sigma of a word is the final form.
    let characters: Vec<char> = folded.chars().collect();
    let mut result = String::with_capacity(folded.len());
    for (index, character) in characters.iter().enumerate() {
        if *character == '\u{03C3}' {
            let after_cased = characters
                .get(index + 1)
                .is_some_and(|next| next.is_alphabetic());
            let before_cased = index > 0 && characters[index - 1].is_alphabetic();
            if before_cased && !after_cased {
                result.push('\u{03C2}');
                continue;
            }
        }
        result.push(*character);
    }
    result
}

/// The log softmax of the CTC head's logits, one row per frame.
fn log_softmax(logits: &[f32], frames: usize, vocab: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; frames * vocab];
    for frame in 0..frames {
        let row = &logits[frame * vocab..(frame + 1) * vocab];
        let mut maximum = f32::NEG_INFINITY;
        for value in row {
            maximum = maximum.max(*value);
        }
        let mut sum = 0.0f64;
        for value in row {
            sum += f64::from(*value - maximum).exp();
        }
        let log_sum = maximum as f64 + sum.ln();
        for (index, value) in row.iter().enumerate() {
            output[frame * vocab + index] = (*value as f64 - log_sum) as f32;
        }
    }
    output
}

/// The Viterbi alignment of `targets` on the emission, as the upstream
/// `torchaudio.functional.forced_align` computes it.
///
/// The states are the blank and the labels of the extended target sequence;
/// a path may stay, advance over a blank or skip it when the labels differ.
fn forced_align(
    log_probs: &[f32],
    frames: usize,
    vocab: usize,
    targets: &[u32],
    blank: u32,
) -> Option<Vec<u32>> {
    let labels = targets.len();
    if labels == 0 {
        return None;
    }
    let states = 2 * labels + 1;
    let mut repeats = 0usize;
    for index in 1..labels {
        if targets[index] == targets[index - 1] {
            repeats += 1;
        }
    }
    if frames < labels + repeats {
        return None;
    }
    let label_of = |state: usize| -> u32 {
        if state.is_multiple_of(2) {
            blank
        } else {
            targets[state / 2]
        }
    };
    let mut alphas = vec![f32::NEG_INFINITY; 2 * states];
    let mut back = vec![0i8; frames * states];
    let mut start = if frames > labels + repeats {
        0usize
    } else {
        1usize
    };
    let mut end = if states == 1 { 1usize } else { 2usize };
    for state in start..end {
        alphas[state] = log_probs[label_of(state) as usize];
    }
    for time in 1..frames {
        if frames - time <= labels + repeats {
            if start % 2 == 1 && targets[start / 2] != targets[start / 2 + 1] {
                start += 1;
            }
            start += 1;
        }
        if time <= labels + repeats {
            if end % 2 == 0 && end < 2 * labels && targets[end / 2 - 1] != targets[end / 2] {
                end += 1;
            }
            end += 1;
        }
        let current = time % 2;
        let previous = (time - 1) % 2;
        for state in 0..states {
            alphas[current * states + state] = f32::NEG_INFINITY;
        }
        let mut first = start;
        if start == 0 {
            alphas[current * states] =
                alphas[previous * states] + log_probs[time * vocab + blank as usize];
            back[time * states] = 0;
            first += 1;
        }
        for state in first..end {
            let stay = alphas[previous * states + state];
            let advance = if state >= 1 {
                alphas[previous * states + state - 1]
            } else {
                f32::NEG_INFINITY
            };
            let skip =
                if state % 2 != 0 && state != 1 && targets[state / 2] != targets[state / 2 - 1] {
                    alphas[previous * states + state - 2]
                } else {
                    f32::NEG_INFINITY
                };
            let (value, pointer) = if skip > advance && skip > stay {
                (skip, 2)
            } else if advance > stay && advance > skip {
                (advance, 1)
            } else {
                (stay, 0)
            };
            back[time * states + state] = pointer;
            alphas[current * states + state] =
                value + log_probs[time * vocab + label_of(state) as usize];
        }
    }
    let last = (frames - 1) % 2;
    let mut state = if alphas[last * states + states - 1] > alphas[last * states + states - 2] {
        states - 1
    } else {
        states - 2
    };
    let mut path = vec![blank; frames];
    for time in (0..frames).rev() {
        path[time] = label_of(state);
        state -= back[time * states + state] as usize;
    }
    Some(path)
}

/// The spans of the repeated tokens of an alignment path, without the blanks.
fn merge_tokens(path: &[u32], blank: u32) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    for index in 1..=path.len() {
        if index == path.len() || path[index] != path[start] {
            if path[start] != blank {
                spans.push((start, index));
            }
            start = index;
        }
    }
    spans
}

/// The dynamic program that places the start and the end of every word.
///
/// The boundaries keep the words in order, each word is at least
/// `min_duration` frames long, each boundary stays within `window` frames of
/// its anchor, and the placement maximizes the boundary scores less the
/// penalty per frame away from the anchors.
fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let positions = start_scores.len();
    let unreachable = -1e18f64;
    let mut previous_start = 0usize;
    let mut previous_values: Vec<f64> = Vec::new();
    let mut previous_best: Vec<f64> = Vec::new();
    let mut previous_best_index: Vec<usize> = Vec::new();
    let mut backpointers: Vec<Option<(usize, Vec<usize>)>> = Vec::new();
    for boundary in 0..2 * anchors.len() {
        let anchor = if boundary % 2 == 0 {
            anchors[boundary / 2].0
        } else {
            anchors[boundary / 2].1
        };
        let low = (anchor - window).floor().max(0.0) as usize;
        let high = ((anchor + window).ceil() as isize).min(positions as isize - 1);
        if high < 0 || low > high as usize {
            return None;
        }
        let high = high as usize;
        let mut values = vec![0.0f64; high - low + 1];
        for (index, value) in values.iter_mut().enumerate() {
            let position = (low + index) as f64;
            let score = if boundary % 2 == 0 {
                start_scores[low + index]
            } else {
                end_scores[low + index]
            };
            *value = score - penalty * (position - anchor).abs();
        }
        if boundary == 0 {
            backpointers.push(None);
        } else {
            let gap = if boundary % 2 == 1 {
                min_duration as isize
            } else {
                0
            };
            let mut indices = vec![0usize; values.len()];
            for index in 0..values.len() {
                let position = (low + index) as isize;
                let latest = (position - gap)
                    .min(previous_start as isize + previous_values.len() as isize - 1)
                    - previous_start as isize;
                let reachable = latest >= 0;
                let latest = latest.max(0) as usize;
                let best = if reachable {
                    previous_best[latest]
                } else {
                    unreachable
                };
                values[index] = if best > unreachable / 2.0 {
                    values[index] + best
                } else {
                    unreachable
                };
                indices[index] = if reachable {
                    previous_best_index[latest]
                } else {
                    0
                };
            }
            backpointers.push(Some((previous_start, indices)));
        }
        let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if maximum < unreachable / 2.0 {
            return None;
        }
        previous_start = low;
        let mut best = vec![0.0f64; values.len()];
        let mut best_index = vec![0usize; values.len()];
        let mut running = f64::NEG_INFINITY;
        let mut running_index = 0usize;
        for index in 0..values.len() {
            if values[index] >= running {
                running = values[index];
                running_index = index;
            }
            best[index] = running;
            best_index[index] = running_index;
        }
        previous_values = values;
        previous_best = best;
        previous_best_index = best_index;
    }
    let mut position = previous_start
        + previous_values
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .unwrap_or(0);
    let mut path = vec![position];
    let mut window_start = previous_start;
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, indices) = backpointers[boundary].as_ref().unwrap();
        position = start + indices[position - window_start];
        window_start = *start;
        path.push(position);
    }
    path.reverse();
    Some(
        (0..anchors.len())
            .map(|word| (path[2 * word], path[2 * word + 1]))
            .collect(),
    )
}

/// The log sigmoid of a value.
fn log_sigmoid(value: f32) -> f64 {
    let value = f64::from(value);
    if value > 0.0 {
        -(1.0 + (-value).exp()).ln()
    } else {
        value - (1.0 + value.exp()).ln()
    }
}

/// The hop of the mel spectrogram, in seconds.
const HOP_DURATION: f32 = 0.01;

/// The tokenizers the alignment needs: the transcript's and the alignment's.
pub(crate) struct Tokenizers<'a> {
    pub(crate) transcript: &'a tokenizers::Tokenizer,
    pub(crate) alignment: &'a tokenizers::Tokenizer,
}

/// The logits of the two alignment heads.
pub(crate) struct HeadLogits<'a> {
    /// The CTC head's logits, one row per encoder frame.
    pub(crate) ctc: &'a [f32],
    /// The number of encoder frames.
    pub(crate) ctc_frames: usize,
    /// The boundary head's logits, one row per spectrogram frame.
    pub(crate) boundary: Option<&'a [f32]>,
    /// The number of spectrogram frames.
    pub(crate) mel_frames: usize,
}

/// The word times of one transcript.
///
/// `ctc_logits` holds the word timestamp head's logits, one row per encoder
/// frame, and `boundary_logits` the word boundary head's logits, one row per
/// spectrogram frame. Without the boundary logits the words keep the CTC
/// head's times.
pub(crate) fn align_words(
    config: &AlignmentConfig,
    text: &str,
    language: Option<&str>,
    tokenizers: &Tokenizers<'_>,
    heads: &HeadLogits<'_>,
) -> Alignment {
    let Tokenizers {
        transcript: tokenizer,
        alignment: alignment_tokenizer,
    } = *tokenizers;
    let HeadLogits {
        ctc: ctc_logits,
        ctc_frames,
        boundary: boundary_logits,
        mel_frames,
    } = *heads;
    let hop_duration = HOP_DURATION;
    let mut alignment = Alignment::default();
    let no_space = times_tokens(language, text);
    let words = match word_labels(
        text,
        no_space,
        tokenizer,
        alignment_tokenizer,
        config.blank_id,
    ) {
        Ok(words) => words,
        Err(error) => {
            alignment.error = Some(error);
            return alignment;
        }
    };
    let mut labels = Vec::new();
    for word in &words {
        labels.extend_from_slice(&word.labels);
    }
    for word in &words {
        if word.labels.is_empty() {
            alignment.unaligned.push(word.text.clone());
        }
    }
    if labels.is_empty() {
        return alignment;
    }
    let mut repeats = 0usize;
    for index in 1..labels.len() {
        if labels[index] == labels[index - 1] {
            repeats += 1;
        }
    }
    // One frame per label, and one more between repeated labels; for faster
    // speech, every frame is split in two.
    let split = if ctc_frames >= labels.len() + repeats {
        1
    } else if ctc_frames * 2 >= labels.len() + repeats {
        2
    } else {
        alignment.error = Some(format!(
            "{ctc_frames} frames are too few for {} CTC labels with {repeats} adjacent repeats, even with each frame split in two.",
            labels.len()
        ));
        return alignment;
    };
    let frames = ctc_frames * split;
    let mut log_probs = log_softmax(ctc_logits, ctc_frames, config.vocab_size);
    if split > 1 {
        let mut repeated = Vec::with_capacity(frames * config.vocab_size);
        for frame in 0..ctc_frames {
            let row = &log_probs[frame * config.vocab_size..(frame + 1) * config.vocab_size];
            repeated.extend_from_slice(row);
            repeated.extend_from_slice(row);
        }
        log_probs = repeated;
    }
    let Some(path) = forced_align(
        &log_probs,
        frames,
        config.vocab_size,
        &labels,
        config.blank_id,
    ) else {
        alignment.error = Some("the CTC labels do not fit the audio".to_string());
        return alignment;
    };
    let spans = merge_tokens(&path, config.blank_id);
    if spans.len() != labels.len() {
        alignment.error = Some(format!(
            "the alignment produced {} spans for {} labels",
            spans.len(),
            labels.len()
        ));
        return alignment;
    }
    // The spans are in frames of the CTC head; the word times are in
    // spectrogram frames.
    let step = config.subsampling_factor / split;
    let mut word_spans: Vec<(String, usize, usize)> = Vec::new();
    let mut span_index = 0usize;
    for word in &words {
        if word.labels.is_empty() {
            continue;
        }
        let first = spans[span_index].0 * step;
        span_index += word.labels.len();
        let last = spans[span_index - 1].1 * step;
        word_spans.push((word.text.clone(), first, last));
    }
    let mut timings = Vec::with_capacity(word_spans.len());
    for (word, start, end) in &word_spans {
        timings.push(WordTiming {
            text: word.clone(),
            start: *start as f32 * hop_duration,
            end: (*end).min(mel_frames) as f32 * hop_duration,
        });
    }
    let Some(boundary_logits) = boundary_logits else {
        alignment.words = timings;
        return alignment;
    };
    // The boundary head's scores, with the last position repeated so that
    // the last word can end there.
    let mut start_scores = Vec::with_capacity(mel_frames + 1);
    let mut end_scores = Vec::with_capacity(mel_frames + 1);
    for frame in 0..mel_frames {
        let row = &boundary_logits[frame * 2..frame * 2 + 2];
        start_scores.push(log_sigmoid(row[0]));
        end_scores.push(log_sigmoid(row[1]));
    }
    if let (Some(last_start), Some(last_end)) =
        (start_scores.last().copied(), end_scores.last().copied())
    {
        start_scores.push(last_start);
        end_scores.push(last_end);
    }
    let anchors: Vec<(f64, f64)> = word_spans
        .iter()
        .map(|(_, start, end)| (*start as f64, *end as f64))
        .collect();
    match place_word_boundaries(
        &start_scores,
        &end_scores,
        &anchors,
        config.boundary_window_frames as f64,
        config.boundary_penalty,
        config.boundary_min_duration_frames,
    ) {
        Some(boundaries) => {
            for (timing, (start, end)) in timings.iter_mut().zip(boundaries) {
                timing.start = start as f32 * hop_duration;
                timing.end = end as f32 * hop_duration;
            }
        }
        None => {
            alignment.error = Some(format!(
                "infeasible word boundary placement: {} words in {mel_frames} spectrogram frames with \
                 `word_boundary_min_duration_frames={}` and `word_boundary_window_frames={}`; the words keep the \
                 word timestamp head's times.",
                word_spans.len(),
                config.boundary_min_duration_frames,
                config.boundary_window_frames
            ));
        }
    }
    alignment.words = timings;
    alignment
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The log probabilities of one emission, with the wanted label per frame.
    fn emission(frames: usize, vocab: usize, wanted: &[usize]) -> Vec<f32> {
        let mut log_probs = vec![0.0f32; frames * vocab];
        for (frame, label) in wanted.iter().enumerate() {
            for value in 0..vocab {
                log_probs[frame * vocab + value] = if value == *label { 0.0 } else { -8.0 };
            }
        }
        log_probs
    }

    #[test]
    fn forced_align_follows_the_emission() {
        // A blank, the first label, a blank, the second label, a blank.
        let log_probs = emission(5, 3, &[0, 1, 0, 2, 0]);
        let path = forced_align(&log_probs, 5, 3, &[1, 2], 0).unwrap();
        assert_eq!(path, [0, 1, 0, 2, 0]);
        assert_eq!(merge_tokens(&path, 0), [(1, 2), (3, 4)]);
    }

    #[test]
    fn forced_align_rejects_too_few_frames() {
        let log_probs = emission(2, 3, &[1, 2]);
        assert!(forced_align(&log_probs, 2, 3, &[1, 2, 2], 0).is_none());
    }

    #[test]
    fn merged_spans_skip_the_blanks_and_the_repeats() {
        let path = [1u32, 1, 0, 2, 2, 0];
        assert_eq!(merge_tokens(&path, 0), [(0, 2), (3, 5)]);
    }

    #[test]
    fn words_are_split_at_the_word_start_marker() {
        assert_eq!(
            split_at_word_start("\u{2581}Hello,\u{2581}world!"),
            ["\u{2581}Hello,", "\u{2581}world!"]
        );
        assert_eq!(
            split_at_word_start("\u{2581}a\u{2581}\u{2581}b"),
            ["\u{2581}a", "\u{2581}", "\u{2581}b"]
        );
    }

    #[test]
    fn case_folding_matches_the_python_one() {
        assert_eq!(nfkc_casefold("Straße"), "strasse");
        assert_eq!(nfkc_casefold("ﬁn"), "fin");
        assert_eq!(nfkc_casefold("ΣΟΦΟΣ"), "σοφος");
        assert_eq!(nfkc_casefold("ΟΔΟΣ"), "οδος");
        assert_eq!(nfkc_casefold("ABC"), "abc");
    }

    #[test]
    fn word_boundaries_follow_the_scores() {
        // Two words, anchored on the frames 2 and 6.
        let mut start_scores = vec![-8.0f64; 12];
        let mut end_scores = vec![-8.0f64; 12];
        start_scores[2] = 0.0;
        end_scores[4] = 0.0;
        start_scores[6] = 0.0;
        end_scores[8] = 0.0;
        let boundaries = place_word_boundaries(
            &start_scores,
            &end_scores,
            &[(2.0, 4.0), (6.0, 8.0)],
            4.0,
            0.05,
            2,
        )
        .unwrap();
        assert_eq!(boundaries, [(2, 4), (6, 8)]);
    }

    #[test]
    fn word_boundaries_refuse_an_impossible_placement() {
        let start_scores = vec![-8.0f64; 12];
        let end_scores = vec![-8.0f64; 12];
        // The words are ten frames apart, but every word is at least six
        // frames long.
        assert!(place_word_boundaries(
            &start_scores,
            &end_scores,
            &[(1.0, 2.0), (10.0, 11.0)],
            1.0,
            0.05,
            6,
        )
        .is_none());
    }
}
