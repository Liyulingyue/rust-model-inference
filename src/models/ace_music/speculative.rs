//! The speculative music stage.
//!
//! The DSpark draft proposes tokens, the target verifies them in **one**
//! forward pass over `[anchor, draft_0, ...]`, and the accepted ones are
//! committed. Two things make the ACE-Music target different from the
//! Qwen3.5 one the shared DSpark path was written for:
//!
//! * the draft reads the loop's **logical visits**, and the engine captures
//!   them at the top of the visit (`src/models/ace_music/session.rs`);
//! * the target's recurrent state cannot be put back by replaying the
//!   recurrent layers alone: their inputs are the loop's hidden states, so
//!   the rollback runs the whole loop over the accepted rows.

use std::sync::Arc;

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::models::dflash::trunk::{DflashSession, DflashWeights};
use crate::models::qwen35::trunk::session::HybridSession;
use crate::ops::kernel::Weight;

use super::drafter::{DrafterPolicy, DrafterSource};
use super::session::AceMusicModel;

/// The draft's sidecar: the package's draft, reduced and loaded.
///
/// The sidecar borrows the package's mapping, so it has to outlive the
/// session it hands out.
pub struct Drafter {
    view: DrafterSource,
    policy: DrafterPolicy,
}

impl Drafter {
    /// Prepare the draft from the package.
    ///
    /// `visits` is the number of logical visits the target's loop runs; the
    /// draft's taps have to name visits of that loop.
    pub fn new(source: Arc<dyn TensorSource>, visits: usize) -> Result<Self, String> {
        let policy = DrafterPolicy::from_source(source.as_ref(), visits)?;
        let view = DrafterSource::new(Arc::clone(&source), &policy)?;
        Ok(Self { view, policy })
    }

    /// The taps the draft reads.
    pub fn taps(&self) -> &[usize] {
        &self.policy.taps
    }

    /// The target's embedding table, which the draft shares.
    ///
    /// The DSpark session takes the embedding by value, and the trunk
    /// keeps its own; the table is read again from the package instead,
    /// which shares the mapping and costs nothing.
    pub fn embedding(&self) -> Result<Weight<'_>, String> {
        super::drafter::target_embedding(self.view.source().as_ref()).ok_or_else(|| {
            "The ACE-Music package has no token embedding for the draft to share".to_string()
        })
    }

    /// The draft's weights.
    pub fn weights(&self) -> Result<DflashWeights<'_>, String> {
        super::drafter::load_weights(&self.view)
    }

    /// A session for one stage.
    ///
    /// The draft embeds its anchor and its masks with the *target's*
    /// embedding table, which the package shares with it.
    pub fn session<'d, 't>(
        &'d self,
        embedding: Weight<'t>,
        n_threads: usize,
        capacity: usize,
        max_rows: usize,
    ) -> Result<DflashSession<'d, 't>, String> {
        let weights = self.weights()?;
        Ok(DflashSession::new(
            weights, embedding, None, n_threads, capacity, max_rows,
        ))
    }
}

/// What one speculative round produced.
#[derive(Debug, Clone)]
pub struct SpecStep {
    /// The tokens to commit: the anchor and the accepted drafts.
    pub tokens: Vec<u32>,
    /// The target's own continuation: the next round's anchor.
    pub next: u32,
    /// How many drafts were accepted.
    pub accepted: usize,
    /// How many drafts were proposed.
    pub drafted: usize,
}

/// What the caller decided about one row of the verification.
#[derive(Debug, Clone, Copy)]
pub struct Decision {
    /// The token the target writes at this position.
    pub token: u32,
    /// Whether the draft's proposal was accepted.
    pub accepted: bool,
}

/// The target's distribution over the vocabulary, after the sampler's chain.
///
/// The chain is the sampler's own: the temperature, the top-k and the
/// top-p.  The result is the support — the ids that survive — and their
/// normalized probabilities.
///
/// The greedy chain (a temperature of zero) leaves one id with probability
/// one, which is the plain decoding's answer.
pub fn target_distribution(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(u32, f32)> {
    if temperature <= 0.0 {
        let mut best = 0usize;
        let mut best_value = f32::NEG_INFINITY;
        for (id, &value) in logits.iter().enumerate() {
            if value > best_value {
                best_value = value;
                best = id;
            }
        }
        return vec![(best as u32, 1.0)];
    }
    let scaled: Vec<f32> = logits.iter().map(|value| value / temperature).collect();
    let mut candidates = crate::ops::sampling::sample_top_k(&scaled, top_k);
    // The nucleus walks the candidates from the largest probability down,
    // so they have to be sorted: the top-k's selection keeps them in the
    // order it found them.
    candidates.sort_by(|left, right| right.1.total_cmp(&left.1));
    if top_p < 1.0 {
        // The nucleus: the smallest set of ids whose probabilities add up
        // to `top_p`.
        let mut sum = 0.0f32;
        let mut keep = 0usize;
        for (_, probability) in &candidates {
            sum += probability;
            keep += 1;
            if sum >= top_p {
                break;
            }
        }
        candidates.truncate(keep);
        let total: f32 = candidates.iter().map(|(_, probability)| probability).sum();
        if total > 0.0 {
            for (_, probability) in candidates.iter_mut() {
                *probability /= total;
            }
        }
    }
    candidates
        .into_iter()
        .map(|(id, probability)| (id as u32, probability))
        .collect()
}

/// A number in `[0, 1)` from a draw.
fn unit(rng: u64) -> f64 {
    ((rng >> 11) as f64) / ((1u64 << 53) as f64)
}

/// The rejection sampling: the form vLLM uses.
///
/// `p` is the target's distribution over the vocabulary and `q` the
/// draft's.  The draft's proposal `x` is accepted with the probability
/// `min(1, p(x) / q(x))`; when the proposal is rejected, the token comes
/// from `norm((p - q)+)`.
///
/// The proposal has to be a *draw* from `q` for the result to be a draw
/// from `p` — that is the whole point of the scheme, and it is why the
/// draft samples instead of taking the largest logit.
pub fn rejection_sample(p: &[(u32, f32)], q: &dyn Fn(u32) -> f32, x: u32, rng: u64) -> (u32, bool) {
    let p_at = |id: u32| {
        p.iter()
            .find(|(candidate, _)| *candidate == id)
            .map(|(_, probability)| *probability)
            .unwrap_or(0.0)
    };
    let q_at = q(x);
    let ratio = p_at(x) / q_at;
    if ratio >= 1.0 {
        return (x, true);
    }
    if ratio > 0.0 && unit(rng) < ratio as f64 {
        return (x, true);
    }
    // The rejection sample: `norm((p - q)+)` over the target's support.
    let weights: Vec<(u32, f32)> = p
        .iter()
        .map(|(id, probability)| (*id, (probability - q(*id)).max(0.0)))
        .filter(|(_, weight)| *weight > 0.0)
        .collect();
    let total: f32 = weights.iter().map(|(_, weight)| weight).sum();
    if total <= 0.0 {
        // The two distributions agree: the target's own draw.
        return (draw_from(p, rng), false);
    }
    let mut rest = unit(rng) as f32 * total;
    for (id, weight) in &weights {
        rest -= weight;
        if rest <= 0.0 {
            return (*id, false);
        }
    }
    (weights[weights.len() - 1].0, false)
}

/// A draw from a distribution.
fn draw_from(p: &[(u32, f32)], rng: u64) -> u32 {
    let total: f32 = p.iter().map(|(_, probability)| probability).sum();
    let mut rest = unit(rng) as f32 * total;
    for (id, probability) in p {
        rest -= probability;
        if rest <= 0.0 {
            return *id;
        }
    }
    p[p.len() - 1].0
}

/// The acceptance.
///
/// The caller owns the stage's rules — the vocabulary the stage may write,
/// the window penalty, the temperature — so the acceptance is a callback:
/// it gets the target's row of logits, the draft's proposal for that
/// position (if there is one) and the draft's own distribution over the
/// vocabulary, and it decides.
///
/// The row is mutated in place: the callback applies the stage's rules to
/// it before it picks.
pub type Accept<'a> = &'a mut dyn FnMut(&mut Vec<f32>, Option<u32>, Option<&[f32]>) -> Decision;

/// One speculative round: the draft, the target's verification and the
/// rollback.
///
/// `token` is the token the target sampled at `position`; its own forward
/// has not run yet, so this round writes its keys and values as well.
pub fn speculative_step<'a, 'm, 's>(
    session: &'s mut HybridSession<'a, 'm, AceMusicModel<'m>>,
    dflash: &mut DflashSession<'_, '_>,
    token: u32,
    position: usize,
    n: usize,
    pool: &Arc<ComputePool>,
    accept: Accept<'_>,
) -> Result<SpecStep, String>
where
    'a: 's,
    'm: 's,
{
    let n_draft = n.min(dflash.n_draft_max());
    if n_draft == 0 {
        return Ok(SpecStep {
            tokens: vec![token],
            next: token,
            accepted: 0,
            drafted: 0,
        });
    }

    // The draft: the sidecar denoises one block after the anchor.
    let draft = dflash.draft_block(token, position, n_draft, dflash.p_min(), pool)?;
    let drafts = draft.tokens;

    // The verification: the target runs the anchor and the whole draft in
    // one forward pass.
    let mut batch = Vec::with_capacity(drafts.len() + 1);
    batch.push(token);
    batch.extend_from_slice(&drafts);
    let positions: Vec<[usize; 4]> = (0..batch.len())
        .map(|offset| {
            let at = position + offset;
            [at, at, at, 0]
        })
        .collect();

    // The recurrent state has to be saved before the pass: a rejected
    // draft cannot be undone by truncating the KV cache alone.
    session.save_mtp_state();
    let embeddings = session.embed_tokens(&batch)?;
    let processed_before = session.processed_tokens();
    session.set_collect_all_logits(true);
    let last = session.step(&embeddings, batch.len(), &positions)?;
    session.set_collect_all_logits(false);

    // The target's own continuation: the logits of row `i` say what the
    // target would produce at the position of draft `i`.
    let mut accepted = 0usize;
    let mut next = 0u32;
    loop {
        let mut logits = if accepted + 1 == batch.len() {
            last.clone()
        } else {
            session.logits_row(accepted)?
        };
        let proposal = drafts.get(accepted).copied();
        // The draft's own distribution over the vocabulary at this
        // position: the acceptance needs it to weigh the proposal.
        let distribution = if proposal.is_some() {
            dflash.draft_distribution(accepted)
        } else {
            None
        };
        let decision = accept(&mut logits, proposal, distribution);
        if proposal.is_some() && decision.accepted {
            accepted += 1;
            continue;
        }
        next = decision.token;
        break;
    }
    let mut tokens = Vec::with_capacity(accepted + 1);
    tokens.push(token);
    tokens.extend_from_slice(&drafts[..accepted]);

    // The draft context has to see the same positions as the target: every
    // row of the verification batch is injected, accepted or not.
    let flat: Vec<usize> = positions.iter().map(|position| position[0]).collect();
    session.dspark_inject(dflash, batch.len(), &flat)?;

    // The rejected drafts left their KV and their recurrent state behind.
    if accepted < drafts.len() {
        let keep = accepted + 1;
        session.restore_mtp_state();
        session.truncate_kv(position + keep, position + batch.len());
        // The recurrent state is the one thing that cannot be truncated:
        // the GDN and short-convolution layers carry it from token to
        // token, and their inputs are the loop's hidden states. So the
        // replay is the whole loop over the accepted rows.
        session.set_processed_tokens(processed_before);
        let kept: Vec<u32> = batch[..keep].to_vec();
        let kept_positions: Vec<[usize; 4]> = positions[..keep].to_vec();
        let embeddings = session.embed_tokens(&kept)?;
        session.step(&embeddings, keep, &kept_positions)?;
    }

    Ok(SpecStep {
        tokens,
        next,
        accepted,
        drafted: drafts.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::{rejection_sample, target_distribution};

    /// A draw sequence the test can replay.
    fn draws(count: usize) -> Vec<u64> {
        let mut state = 0x2545F4914F6CDD1Du64;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            })
            .collect()
    }

    /// The rejection sampling draws the target's distribution.
    ///
    /// The draft's proposal is a draw from `q`, and the acceptance either
    /// keeps it or replaces it with a draw from `norm((p - q)+)`. The
    /// result has to be the target's distribution — that is the whole
    /// point of the scheme, and it is what makes the speculation safe.
    #[test]
    fn the_rejection_sampling_draws_the_targets_distribution() {
        // The target's distribution and a draft's that leans elsewhere.
        let p = vec![(10u32, 0.5f32), (11, 0.3), (12, 0.2)];
        let q_values = [(10u32, 0.2f32), (11, 0.3), (12, 0.5)];
        let q = |id: u32| -> f32 {
            q_values
                .iter()
                .find(|(candidate, _)| *candidate == id)
                .map(|(_, value)| *value)
                .unwrap_or(0.0)
        };
        // The draft's proposals: draws from q.
        let mut counts = [0usize; 3];
        let mut state = 0x9E3779B97F4A7C15u64;
        let rounds = 60_000;
        for _ in 0..rounds {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Draw the proposal from q.
            let mut rest = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            let mut proposal = 10u32;
            for (id, value) in q_values {
                rest -= value as f64;
                if rest <= 0.0 {
                    proposal = id;
                    break;
                }
            }
            // The acceptance draws again: the two draws have to be
            // independent, or the acceptance sees the proposal's own
            // number.
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let (token, _) = rejection_sample(&p, &q, proposal, state);
            match token {
                10 => counts[0] += 1,
                11 => counts[1] += 1,
                12 => counts[2] += 1,
                other => panic!("the sampling wrote an id outside the support: {other}"),
            }
        }
        // The target's distribution: 0.5 / 0.3 / 0.2.
        for (index, expected) in [0.5f32, 0.3, 0.2].iter().enumerate() {
            let seen = counts[index] as f32 / rounds as f32;
            assert!(
                (seen - expected).abs() < 0.01,
                "id {}: the sampling drew {seen}, the target's distribution says {expected}",
                10 + index
            );
        }
    }

    /// The target's distribution follows the sampler's chain.
    #[test]
    fn the_target_distribution_follows_the_chain() {
        // The greedy chain leaves one id.
        let logits = vec![0.1f32, 2.0, 0.3, 1.0];
        let distribution = target_distribution(&logits, 0.0, 100, 1.0);
        assert_eq!(distribution, vec![(1u32, 1.0f32)]);

        // The top-k keeps the two largest, and the top-p cuts the nucleus.
        let distribution = target_distribution(&logits, 1.0, 2, 1.0);
        assert_eq!(distribution.len(), 2);
        assert_eq!(distribution[0].0, 1);
        assert_eq!(distribution[1].0, 3);
        let total: f32 = distribution.iter().map(|(_, value)| value).sum();
        assert!((total - 1.0).abs() < 1e-6);

        // The nucleus keeps the first id alone when it already carries the
        // whole probability mass.
        let distribution = target_distribution(&logits, 1.0, 100, 0.4);
        assert_eq!(distribution.len(), 1);
        assert_eq!(distribution[0].0, 1);
    }
}
