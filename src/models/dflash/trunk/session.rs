//! The session of a DFlash / DSpark draft model: its KV cache, its
//! scratchpad, and the two driving operations.
//!
//! * [`DflashSession::inject_target_features`] is the encoder pass: it turns
//!   the target model's per-layer hidden states into the draft's KV cache
//!   (llama.cpp's `graph<false>` with `ubatch.embd` set).
//! * [`DflashSession::draft_block`] is the decode pass: it denoises one
//!   `[anchor, MASK, ...]` block and applies the DSpark heads — the Markov
//!   head's bias, the confidence head's `p_min` gate, and the greedy pick.
//!
//! The block layout follows `common/speculative.cpp`'s
//! `common_speculative_impl_draft_dflash::draft`:
//!
//! ```text
//! sample_from_anchor  (this repo's files): slot 0 is the anchor *and* a
//!     prediction slot, so a `block_size` block drafts `block_size` tokens.
//! !sample_from_anchor (SpecForge exports): slot 0 is a bonus token, not a
//!     prediction slot; `block_size - 1` slots draft `block_size - 1` tokens.
//! ```

use super::forward::{decode_block, inject_target_features};
use super::scratch::DflashScratchpad;
use super::weights::DflashWeights;
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::Weight;

/// The draft's own KV cache.
///
/// The layout is `[layer][position][kv head][dimension]` — one contiguous
/// block per layer, positions linear (the caller sizes the cache to the
/// target's context, so positions never wrap).
pub struct DflashKvState {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub n_layer: usize,
    pub capacity: usize,
    /// One row of one layer: `n_head_kv * n_embd_head`.
    pub kv_stride: usize,
    /// One past the highest position ever written.
    pub n_filled: usize,
}

impl DflashKvState {
    fn new(n_layer: usize, capacity: usize, kv_stride: usize) -> Self {
        Self {
            k: vec![0.0f32; n_layer * capacity * kv_stride],
            v: vec![0.0f32; n_layer * capacity * kv_stride],
            n_layer,
            capacity,
            kv_stride,
            n_filled: 0,
        }
    }
}

/// One round's draft: the proposed tokens and, when the file carries the
/// confidence head, each position's acceptance estimate.
#[derive(Debug, Default, Clone)]
pub struct DsparkDraft {
    pub tokens: Vec<u32>,
    pub confidences: Vec<f32>,
}

/// The Markov head's context state: the mixed target features (`f_rnn`) of
/// the positions the draft has seen.
///
/// The Inkling 2 variant's Markov head reads the state of the token *before*
/// the block's anchor, so the state has to survive until the next round.
/// Upstream keeps the last `block_size + 1` positions of every sequence
/// (llama.cpp's `ctx_embd` / `ctx_pos` in
/// `common_speculative_impl_draft_dspark`); the same ring buffer does it
/// here.
struct ContextStates {
    /// The rows, `n_slots` of them.
    rows: Vec<f32>,
    /// The position every slot holds, `usize::MAX` when the slot is empty.
    pos: Vec<usize>,
    n_slots: usize,
    n_embd: usize,
}

impl ContextStates {
    fn new(n_slots: usize, n_embd: usize) -> Self {
        Self {
            rows: vec![0.0f32; n_slots * n_embd],
            pos: vec![usize::MAX; n_slots],
            n_slots: n_slots.max(1),
            n_embd,
        }
    }

    /// Remember the state of one position.
    fn store(&mut self, position: usize, row: &[f32]) {
        let slot = position % self.n_slots;
        let at = slot * self.n_embd;
        self.rows[at..at + self.n_embd].copy_from_slice(&row[..self.n_embd]);
        self.pos[slot] = position;
    }

    /// The state of one position, if it is still in the buffer.
    fn get(&self, position: usize) -> Option<&[f32]> {
        let slot = position % self.n_slots;
        if self.pos[slot] != position {
            return None;
        }
        Some(&self.rows[slot * self.n_embd..(slot + 1) * self.n_embd])
    }
}

pub struct DflashSession<'d, 't> {
    pub weights: DflashWeights<'d>,
    /// The target's token embedding table, shared with the draft exactly as
    /// llama.cpp shares it through `ctx_other`.
    token_embd: Weight<'t>,
    /// The target's output projection, shared with the draft when the draft
    /// has no head of its own (llama.cpp's `get_lm_head` fallback).
    target_head: Option<Weight<'t>>,
    kv: DflashKvState,
    scratch: DflashScratchpad,
    mask_token: u32,
    /// The confidence gate: positions whose acceptance estimate falls below
    /// it are cut from the draft. Zero disables the gate.
    p_min: f32,
    /// The Markov head's context state, one row per position.
    context: ContextStates,
    /// Whether the draft's proposals are draws from its distribution
    /// instead of the largest logit.
    ///
    /// The speculative sampling's guarantee needs a draw: the acceptance
    /// ratio `min(1, p(x) / q(x))` only leaves the target's distribution
    /// intact when the proposal is a sample from the draft's.  The greedy
    /// pick is llama.cpp's, and it is the default here too.
    sample_drafts: bool,
    /// The seed of the draft's draws.
    draft_rng: u64,
}

impl<'d, 't> DflashSession<'d, 't> {
    /// Build the session.
    ///
    /// `capacity` is the number of positions the KV cache holds — the
    /// target's context, since the draft runs over the same positions.
    /// `max_rows` is the row count the scratchpad is sized for: the larger
    /// of the block size and one encoder-injection chunk.
    pub fn new(
        weights: DflashWeights<'d>,
        token_embd: Weight<'t>,
        target_head: Option<Weight<'t>>,
        n_threads: usize,
        capacity: usize,
        max_rows: usize,
    ) -> Self {
        let config = &weights.config;
        let mask_token = config.mask_token;
        let n_layer = config.n_layer;
        let kv_stride = config.n_head_kv * config.n_embd_head_k;
        // The vocabulary the sampler reads: the Markov head's width (the
        // tokenizer's vocabulary), or the target's when the draft has no
        // Markov head at all.
        let n_vocab = if config.n_vocab > 0 {
            config.n_vocab
        } else {
            token_embd.n_out
        };
        let block_size = config.block_size;
        // The head's own width: the target's projection is padded past the
        // vocabulary, and the matmul needs room for all of its rows.
        let n_head_out = weights
            .output
            .as_ref()
            .map(|head| head.n_out)
            .or_else(|| target_head.as_ref().map(|head| head.n_out))
            .unwrap_or(n_vocab);
        let scratch = DflashScratchpad::new(
            config,
            n_vocab,
            max_rows.max(block_size),
            n_threads,
            capacity,
            n_head_out,
        );
        let context = ContextStates::new(block_size + 1, config.n_embd);
        Self {
            mask_token,
            weights,
            token_embd,
            target_head,
            kv: DflashKvState::new(n_layer, capacity, kv_stride),
            scratch,
            p_min: 0.0,
            context,
            sample_drafts: false,
            draft_rng: 0,
        }
    }

    /// Draw the draft's proposals from its distribution.
    ///
    /// `seed` is the seed of the draws; the session advances it on every
    /// proposal, so a round's proposals differ.
    pub fn set_sample_drafts(&mut self, sample: bool, seed: u64) {
        self.sample_drafts = sample;
        self.draft_rng = seed | 1;
        if sample {
            // The buffers for the distribution grow only when the session
            // draws its proposals: they are as large as the logits.
            let n_vocab = self.scratch.n_vocab;
            let rows = self.scratch.max_rows;
            if self.scratch.draft_biased.len() != n_vocab {
                self.scratch.draft_biased = vec![0.0f32; n_vocab];
            }
            if self.scratch.draft_probs.len() != n_vocab * rows {
                self.scratch.draft_probs = vec![0.0f32; n_vocab * rows];
            }
        }
    }

    /// The draft's distribution over the sampler's vocabulary at one
    /// position of the last block.
    ///
    /// The values are the probabilities of the biased logits — the head's
    /// own plus the Markov head's bias — scattered into the target's
    /// vocabulary.  They are only there when the session draws its
    /// proposals.
    pub fn draft_distribution(&self, slot: usize) -> Option<&[f32]> {
        let n_vocab = self.scratch.n_vocab;
        let start = slot * n_vocab;
        let end = start + n_vocab;
        if end > self.scratch.draft_probs.len() {
            return None;
        }
        Some(&self.scratch.draft_probs[start..end])
    }

    /// The next number of a draw sequence.
    fn advance(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// The confidence gate: draft positions whose acceptance estimate falls
    /// below it are cut. Zero disables the gate.
    pub fn p_min(&self) -> f32 {
        self.p_min
    }

    /// Set the confidence gate.
    pub fn set_p_min(&mut self, p_min: f32) {
        self.p_min = p_min;
    }

    /// The encoder's input width: `target_layers.len()` times the target's
    /// hidden size.
    pub fn n_embd_enc(&self) -> usize {
        self.weights.n_embd_enc
    }

    /// The vocabulary the sampler reads: the target's.
    pub fn n_vocab(&self) -> usize {
        self.scratch.n_vocab
    }

    /// The mask token, in the target's vocabulary.
    pub fn mask_token(&self) -> u32 {
        self.mask_token
    }

    /// One past the highest position ever written into the KV cache.
    pub fn kv_n_filled(&self) -> usize {
        self.kv.n_filled
    }

    /// The maximum draft one round can propose.
    pub fn n_draft_max(&self) -> usize {
        if self.weights.config.sample_from_anchor {
            self.weights.config.block_size
        } else {
            self.weights.config.block_size - 1
        }
    }

    /// The encoder pass: write the target's per-layer hidden states into
    /// the draft's KV cache.
    ///
    /// `hidden` is `[rows][target_layers.len() * n_embd_target]` — each row
    /// the target's hidden state at each `target_layers` entry, concatenated
    /// in layer order.
    pub fn inject_target_features(
        &mut self,
        hidden: &[f32],
        positions: &[usize],
        pool: &ComputePool,
    ) -> Result<(), String> {
        inject_target_features(
            &self.weights,
            hidden,
            positions,
            &mut self.kv,
            &mut self.scratch,
            pool,
        )?;
        // The Markov head's context: the mixed target features of every
        // injected position (the Inkling 2 variant's `f_rnn`).
        if self.weights.markov_ctx_mix.is_some() {
            let n_embd = self.scratch.n_embd;
            for row in 0..positions.len() {
                let at = row * n_embd;
                self.context
                    .store(positions[row], &self.scratch.f_rnn[at..at + n_embd]);
            }
        }
        Ok(())
    }

    /// Draft one block after `anchor` (the last committed token, at absolute
    /// position `position`).
    ///
    /// Returns at most `n_draft` tokens, in position order — the tokens the
    /// decoder predicts for `position + 1 ..= position + n_draft`, each gated
    /// by the confidence head when `p_min > 0`.
    pub fn draft_block(
        &mut self,
        anchor: u32,
        position: usize,
        n_draft: usize,
        p_min: f32,
        pool: &ComputePool,
    ) -> Result<DsparkDraft, String> {
        let config = &self.weights.config;
        // The draw sequence is a local of the block, so the borrow of the
        // scratch does not conflict with it.
        let mut rng = self.draft_rng;
        let n_block = if config.sample_from_anchor {
            n_draft
        } else {
            n_draft + 1
        };
        if n_block > config.block_size {
            return Err(format!(
                "DFlash draft block {n_block} exceeds the trained block size {}",
                config.block_size
            ));
        }
        if position + n_block > self.kv.capacity {
            return Err(format!(
                "DFlash draft position {} + block {n_block} exceeds the cache capacity {}",
                position, self.kv.capacity
            ));
        }

        // The noise block: the anchor followed by masks.
        let mut tokens = vec![self.mask_token; n_block];
        tokens[0] = anchor;
        let positions: Vec<usize> = (position..position + n_block).collect();
        // The head the decoder projects with: the draft's own, or the
        // target's when the draft shares it (llama.cpp's `get_lm_head`).
        let head: &Weight<'_> = match self.weights.output.as_ref() {
            Some(head) => head,
            None => self.target_head.as_ref().ok_or_else(|| {
                "DFlash draft has no output head and the target's was not shared".to_string()
            })?,
        };
        decode_block(
            &self.weights,
            &self.token_embd,
            head,
            &tokens,
            &positions,
            &mut self.kv,
            &mut self.scratch,
            pool,
        )?;

        if config.has_markov_context {
            return self.draft_block_rnn(anchor, position, n_block, p_min, pool);
        }

        let n_vocab = self.scratch.n_vocab;
        let n_embd = self.scratch.n_embd;
        // With `sample_from_anchor` every slot — the anchor's included — is a
        // prediction slot; without it slot 0 is a bonus token and the
        // predictions start at slot 1.
        let i_draft_beg = if config.sample_from_anchor { 0 } else { 1 };
        let markov_w1 = self
            .weights
            .markov_w1
            .as_ref()
            .ok_or_else(|| "DFlash draft (no Markov head) is not supported here".to_string())?;
        let markov_w2 = self
            .weights
            .markov_w2
            .as_ref()
            .ok_or_else(|| "DSpark draft is missing markov_w2".to_string())?;
        let has_conf = self.weights.conf_proj.is_some();

        let mut draft = DsparkDraft::default();
        // The Markov chain's first state: the anchor.
        let mut prev = anchor as usize;
        let debug = std::env::var("RMI_DFLASH_DEBUG").is_ok();
        for slot in i_draft_beg..n_block {
            let w1_prev = markov_w1.row(prev)?;
            if debug {
                eprintln!(
                    "dflash[{slot}]: w1_prev[0..4] = {:?} (prev={prev})",
                    &w1_prev[..4.min(w1_prev.len())]
                );
            }

            // bias = markov_w2 @ markov_w1[prev], scattered into the
            // sampler's vocabulary (zero outside the draft's rows).
            let bias = &mut self.scratch.markov_bias[..n_vocab];
            match &self.weights.d2t {
                Some(map) => {
                    bias.fill(0.0);
                    let n_draft_vocab = self.scratch.n_vocab_draft;
                    self.scratch.prepared.prepare(
                        &w1_prev,
                        1,
                        markov_w2.n_in,
                        markov_w2.needs_q8_0_activation(),
                        markov_w2.uses_q8_k(),
                    )?;
                    let raw = &mut self.scratch.head[..n_draft_vocab];
                    self.scratch
                        .prepared
                        .matmul(markov_w2, &w1_prev, raw, pool)?;
                    for (draft_row, value) in raw.iter().enumerate() {
                        let target = map[draft_row] as usize;
                        if target < n_vocab {
                            bias[target] = *value;
                        }
                    }
                }
                None => {
                    if self.scratch.n_vocab_draft != n_vocab {
                        return Err(
                            "DSpark draft has no d2t but a reduced head vocabulary".to_string()
                        );
                    }
                    self.scratch.prepared.prepare(
                        &w1_prev,
                        1,
                        markov_w2.n_in,
                        markov_w2.needs_q8_0_activation(),
                        markov_w2.uses_q8_k(),
                    )?;
                    self.scratch.prepared.matmul(
                        markov_w2,
                        &w1_prev,
                        &mut bias[..n_vocab],
                        pool,
                    )?;
                }
            }

            // The confidence head: sigmoid(conf_proj . [hidden; markov] + b).
            let mut confidence = 1.0f32;
            if has_conf {
                let conf_proj = self.weights.conf_proj.as_ref().unwrap();
                let feat = &mut self.scratch.conf_feat[..n_embd + markov_w1.rank];
                feat[..n_embd]
                    .copy_from_slice(&self.scratch.hidden[slot * n_embd..(slot + 1) * n_embd]);
                feat[n_embd..].copy_from_slice(&w1_prev);
                let mut conf_out = [0.0f32; 1];
                self.scratch.prepared.prepare(
                    feat,
                    1,
                    conf_proj.n_in,
                    conf_proj.needs_q8_0_activation(),
                    conf_proj.uses_q8_k(),
                )?;
                self.scratch
                    .prepared
                    .matmul(conf_proj, feat, &mut conf_out, pool)?;
                confidence = 1.0
                    / (1.0
                        + (-conf_out[0]
                            + self.weights.conf_proj_bias.first().copied().unwrap_or(0.0))
                        .exp());
                if debug {
                    eprintln!(
                        "dflash[{slot}]: hidden[0..4] = {:?} conf_out = {conf_out:?} bias = {:?}",
                        &self.scratch.hidden[slot * n_embd..slot * n_embd + 4],
                        self.weights.conf_proj_bias.as_slice()
                    );
                }
            }

            // Truncate below the confidence threshold, before the pick.
            if p_min > 0.0 && confidence < p_min {
                break;
            }

            // The pick over the biased logits.  llama.cpp samples through a
            // top-k=10 chain and takes the first candidate, which is the
            // argmax; the speculative sampling needs a draw instead, and
            // the distribution is kept for the acceptance.
            let base = &self.scratch.logits[slot * n_vocab..(slot + 1) * n_vocab];
            let best = if self.sample_drafts {
                let draw = Self::advance(&mut rng);
                let biased = &mut self.scratch.draft_biased[..n_vocab];
                for (index, value) in biased.iter_mut().enumerate() {
                    *value = base[index] + bias[index];
                }
                let highest = biased.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for value in biased.iter_mut() {
                    *value = (*value - highest).exp();
                    sum += *value;
                }
                if sum > 0.0 {
                    for value in biased.iter_mut() {
                        *value /= sum;
                    }
                }
                let start = slot * n_vocab;
                self.scratch.draft_probs[start..start + n_vocab].copy_from_slice(biased);
                let mut rest = ((draw >> 11) as f64) / ((1u64 << 53) as f64);
                let mut pick = n_vocab - 1;
                for (index, probability) in biased.iter().enumerate() {
                    rest -= *probability as f64;
                    if rest <= 0.0 {
                        pick = index;
                        break;
                    }
                }
                pick
            } else {
                let mut best = 0usize;
                let mut best_value = f32::NEG_INFINITY;
                for (id, (logit, bias)) in base.iter().zip(bias.iter()).enumerate() {
                    let value = logit + bias;
                    if value > best_value {
                        best_value = value;
                        best = id;
                    }
                }
                best
            };
            draft.tokens.push(best as u32);
            draft.confidences.push(confidence);
            prev = best;
        }
        self.draft_rng = rng;
        Ok(draft)
    }

    /// The recurrent (`rnn_hidden`) Markov head of the Inkling 2 variant.
    ///
    /// The head keeps a gated state across the block's positions:
    ///
    /// ```text
    /// joint  = [state, markov_w1[prev], hidden_i, f_rnn]
    /// joint  = joint_proj . joint + joint_proj_bias          (3 * rank)
    /// gate   = sigmoid(joint[0 .. rank])
    /// cand   = tanh(joint[rank .. 2 * rank])
    /// state  = cand + gate * (state - cand)
    /// markov = tanh(joint[2 * rank .. 3 * rank])
    /// bias   = markov_w2 . markov + markov_w2_bias
    /// ```
    ///
    /// and the pick is the argmax of the biased logits. This is
    /// llama.cpp's `build_dspark_markov_head` with the recurrent head
    /// (`src/models/dspark.cpp`).
    fn draft_block_rnn(
        &mut self,
        anchor: u32,
        position: usize,
        n_block: usize,
        p_min: f32,
        pool: &ComputePool,
    ) -> Result<DsparkDraft, String> {
        let config = &self.weights.config;
        let n_vocab = self.scratch.n_vocab;
        let n_embd = self.scratch.n_embd;
        let i_draft_beg = if config.sample_from_anchor { 0 } else { 1 };
        let markov_w1 = self
            .weights
            .markov_w1
            .as_ref()
            .ok_or_else(|| "DSpark draft is missing markov_w1".to_string())?;
        let markov_w2 = self
            .weights
            .markov_w2
            .as_ref()
            .ok_or_else(|| "DSpark draft is missing markov_w2".to_string())?;
        let joint_proj = self
            .weights
            .joint_proj
            .as_ref()
            .ok_or_else(|| "DSpark draft is missing its joint projection".to_string())?;
        if self.weights.conf_proj.is_some() {
            return Err(
                "the recurrent DSpark head and the confidence head cannot share a block"
                    .to_string(),
            );
        }
        let rank = markov_w1.rank;
        if markov_w2.n_out != n_vocab {
            return Err(format!(
                "DSpark draft's Markov head projects {} rows but the sampler reads {n_vocab}",
                markov_w2.n_out
            ));
        }
        if joint_proj.n_in != 2 * rank + 2 * n_embd {
            return Err(format!(
                "DSpark draft's joint projection reads {} values, expected {}",
                joint_proj.n_in,
                2 * rank + 2 * n_embd
            ));
        }
        // The context state of the token *before* the anchor: the Markov head
        // reads the last committed token's mixed target features.
        let context_position = position
            .checked_sub(1)
            .ok_or_else(|| "the DSpark draft cannot draft at position 0".to_string())?;
        let f_rnn = self
            .context
            .get(context_position)
            .ok_or_else(|| {
                format!("the DSpark draft has no context state for position {context_position}")
            })?
            .to_vec();

        // The state starts at zero for every block (llama.cpp's `state` is
        // filled with zeros before the loop).
        self.scratch.rnn_state.fill(0.0);

        let mut draft = DsparkDraft::default();
        let mut prev = anchor as usize;
        for slot in i_draft_beg..n_block {
            let w1_prev = markov_w1.row(prev)?;

            // The joint input: [state, markov_w1[prev], hidden_i, f_rnn].
            {
                let scratch = &mut self.scratch;
                let state = &scratch.rnn_state;
                let hidden = &scratch.hidden;
                let joint = &mut scratch.joint;
                joint[..rank].copy_from_slice(&state[..rank]);
                joint[rank..2 * rank].copy_from_slice(&w1_prev);
                joint[2 * rank..2 * rank + n_embd]
                    .copy_from_slice(&hidden[slot * n_embd..(slot + 1) * n_embd]);
                joint[2 * rank + n_embd..2 * rank + 2 * n_embd].copy_from_slice(&f_rnn);
            }

            // joint = joint_proj . joint + joint_proj_bias
            {
                let scratch = &mut self.scratch;
                let joint = &scratch.joint;
                let out = &mut scratch.joint_out[..3 * rank];
                scratch.prepared.prepare(
                    joint,
                    1,
                    joint_proj.n_in,
                    joint_proj.needs_q8_0_activation(),
                    joint_proj.uses_q8_k(),
                )?;
                scratch.prepared.matmul(joint_proj, joint, out, pool)?;
            }
            for (value, bias) in self.scratch.joint_out[..3 * rank]
                .iter_mut()
                .zip(self.weights.joint_proj_bias.iter())
            {
                *value += bias;
            }

            // The gate: state = cand + gate * (state - cand).
            {
                let scratch = &mut self.scratch;
                let out = &scratch.joint_out[..3 * rank];
                let state = &mut scratch.rnn_state;
                for index in 0..rank {
                    let gate = 1.0f32 / (1.0 + (-out[index]).exp());
                    let cand = out[rank + index].tanh();
                    state[index] = cand + gate * (state[index] - cand);
                }
                // The Markov row: tanh of the third chunk.
                let markov = &mut scratch.markov_row[..rank];
                for index in 0..rank {
                    markov[index] = out[2 * rank + index].tanh();
                }
            }

            // bias = markov_w2 . markov + markov_w2_bias
            {
                let scratch = &mut self.scratch;
                let markov = &scratch.markov_row[..rank];
                let bias = &mut scratch.markov_bias[..n_vocab];
                scratch.prepared.prepare(
                    markov,
                    1,
                    markov_w2.n_in,
                    markov_w2.needs_q8_0_activation(),
                    markov_w2.uses_q8_k(),
                )?;
                scratch.prepared.matmul(markov_w2, markov, bias, pool)?;
                for (value, addend) in bias.iter_mut().zip(self.weights.markov_w2_bias.iter()) {
                    *value += addend;
                }
            }

            // The greedy pick over the biased logits — llama.cpp samples
            // through a top-k=10 chain and takes the first candidate, which
            // is the argmax.
            let scratch = &self.scratch;
            let base = &scratch.logits[slot * n_vocab..(slot + 1) * n_vocab];
            let bias = &scratch.markov_bias[..n_vocab];
            let mut best = 0usize;
            let mut best_value = f32::NEG_INFINITY;
            for (id, (logit, bias)) in base.iter().zip(bias.iter()).enumerate() {
                let value = logit + bias;
                if value > best_value {
                    best_value = value;
                    best = id;
                }
            }
            let _ = p_min;
            draft.tokens.push(best as u32);
            draft.confidences.push(1.0);
            prev = best;
        }
        Ok(draft)
    }
}
