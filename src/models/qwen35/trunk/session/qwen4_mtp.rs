//! Qwen4 speculative session operations, separate from Qwen3.5's GDN replay.

use super::{
    prefill_chunks, HybridSession, HybridTrunk, HybridTrunkModel, KvCache, MtpGeneration, MtpStep,
    Qwen35Scratchpad,
};
use crate::core::thread_pool::ComputePool;
use crate::ops::sampling::argmax;

pub(super) struct Qwen4DraftState {
    kv: KvCache,
    scratch: Qwen35Scratchpad,
    /// Next committed physical row; speculative proposals never advance it.
    committed: usize,
    pending: Vec<f32>,
}

impl Qwen4DraftState {
    fn new(trunk: &HybridTrunk<'_>, capacity: usize) -> Self {
        let cfg = &trunk.config;
        let streams = cfg.qwen4.as_ref().unwrap().hc;
        Self {
            kv: KvCache::new_f32(1, capacity, cfg.n_embd_gqa()),
            // eh_proj treats the streams as independent rows in one batch.
            scratch: Qwen35Scratchpad::new(cfg, streams),
            committed: 0,
            pending: vec![0.0; cfg.n_embd * streams],
        }
    }

    /// Only cache rows made from committed TARGET hidden states persist. The
    /// same physical rows may previously have held uncommitted proposal keys.
    fn catch_up(
        &mut self,
        trunk: &HybridTrunk<'_>,
        tokens: &[u32],
        target: &[f32],
        pool: &ComputePool,
    ) -> Result<(), String> {
        let width = self.pending.len();
        if target.len() != tokens.len() * width {
            return Err("wrong Qwen4 MTP target hidden shape".into());
        }
        let mut prev = self.pending.as_slice();
        for (i, (&token, current)) in tokens.iter().zip(target.chunks_exact(width)).enumerate() {
            trunk.forward_qwen4_mtp(
                token,
                prev,
                self.committed + i,
                &mut self.kv,
                &mut self.scratch,
                pool,
                false,
                None,
            )?;
            prev = current;
        }
        if !tokens.is_empty() {
            self.pending
                .copy_from_slice(&target[target.len() - width..]);
            self.committed += tokens.len();
        }
        Ok(())
    }

    fn propose(
        &mut self,
        trunk: &HybridTrunk<'_>,
        mut token: u32,
        n: usize,
        pool: &ComputePool,
        mut head: Option<&mut Option<crate::vulkan::qwen4::VulkanOutput>>,
    ) -> Result<Vec<u32>, String> {
        let mut hidden = self.pending.clone();
        let mut proposals = Vec::with_capacity(n);
        for row in 0..n {
            let draft = trunk
                .forward_qwen4_mtp(
                    token,
                    &hidden,
                    self.committed + row,
                    &mut self.kv,
                    &mut self.scratch,
                    pool,
                    true,
                    head.as_mut().map(|head| &mut **head),
                )?
                .ok_or("Qwen4 MTP did not return its draft logits")?;
            token = argmax(&draft.logits) as u32;
            proposals.push(token);
            hidden = draft.hidden;
        }
        Ok(proposals)
    }
}

impl<'a, 'm, M: HybridTrunkModel<'m>> HybridSession<'a, 'm, M> {
    pub(super) fn qwen4_prefill_mtp(
        &mut self,
        tokens: &[u32],
        positions: &[[usize; 4]],
    ) -> Result<Vec<f32>, String> {
        if self.model.trunk().qwen4_mtp.is_none() {
            return Err("Qwen4 checkpoint has no MTP head".into());
        }
        if self.processed_tokens != 0
            || tokens.is_empty()
            || tokens.len() != positions.len()
            || tokens.len() > self.capacity
            || tokens
                .iter()
                .any(|&id| id as usize >= self.model.trunk().config.vocab_size)
            || positions
                .iter()
                .enumerate()
                .any(|(i, &p)| p != [i, i, i, 0])
        {
            return Err(
                "Qwen4 MTP prefill requires a fresh session and contiguous text positions".into(),
            );
        }
        #[cfg(feature = "vulkan")]
        if let Some(scratch) = self.scratch.qwen4.as_mut() {
            crate::vulkan::qwen4::VulkanOutput::disable_mixer_for_mtp(
                &mut scratch.vulkan_output,
                &self.model.trunk().output_weight,
            );
            if let Some(layers) = scratch.vulkan_layers.as_mut() {
                // The draft reads the host residual; the device owns it.
                layers.disable("MTP verification needs the host residual");
            }
            // The chain stays on: the draft block is a block of its own, so
            // it runs on the host (see `forward_qwen4_mtp`), and the chain's
            // recurrent state has a shadow to put back (see
            // `verify_qwen4_mtp`).
        }
        let mut draft = Qwen4DraftState::new(self.model.trunk(), self.capacity);
        let width = draft.pending.len();
        let mut logits = Vec::new();
        for range in prefill_chunks(tokens.len(), self.prefill_batch_size) {
            let ids = &tokens[range.clone()];
            logits = self.step_with_tokens(ids, &positions[range])?;
            let hidden = &self.scratch.qwen4.as_ref().unwrap().hc_res[..ids.len() * width];
            draft.catch_up(self.model.trunk(), ids, hidden, &self.pool)?;
        }
        self.qwen4_draft = Some(Box::new(draft));
        Ok(logits)
    }

    pub(super) fn qwen4_generate_mtp(
        &mut self,
        logits: &[f32],
        max_tokens: usize,
        n_drafts: usize,
    ) -> Result<MtpGeneration, String> {
        if self.qwen4_draft.is_none()
            || logits.len() != self.model.trunk().config.vocab_size
            || logits.iter().any(|v| !v.is_finite())
        {
            return Err("Qwen4 MTP needs successful prefill with its draft head".into());
        }
        if max_tokens > self.capacity - self.processed_tokens {
            return Err("Qwen4 MTP generation exceeds session capacity".into());
        }
        let mut next = argmax(logits) as u32;
        let mut generation = MtpGeneration::default();
        while generation.tokens.len() < max_tokens {
            let allowance = max_tokens - generation.tokens.len() - 1;
            let n = allowance.min(n_drafts).min(self.prefill_batch_size - 1);
            let step = self.qwen4_mtp_round(next, n)?;
            generation.rounds += 1;
            generation.drafted += step.drafted;
            generation.accepted += step.accepted;
            generation.tokens.extend(step.tokens);
            next = step.next;
        }
        Ok(generation)
    }

    fn qwen4_mtp_round(&mut self, bonus: u32, n: usize) -> Result<MtpStep, String> {
        let mut draft = self
            .qwen4_draft
            .take()
            .ok_or("Qwen4 MTP has no draft session")?;
        let result = (|| {
            let base = self.processed_tokens;
            if draft.committed != base
                || self.next_position != base
                || n >= self.prefill_batch_size
                || n >= self.capacity.saturating_sub(base)
            {
                return Err(
                    "Qwen4 MTP target/draft position or verification batch mismatch".into(),
                );
            }
            let mut batch = vec![bonus];
            // The draft's vocabulary projection goes to the device when the
            // session has a head for it. The head lives in the session's
            // scratch and the draft has one of its own, so it is handed
            // over for the duration of the draft.
            #[cfg(feature = "vulkan")]
            let head = self.scratch.qwen4.as_mut().map(|q| &mut q.vulkan_output);
            #[cfg(not(feature = "vulkan"))]
            let head: Option<&mut Option<crate::vulkan::qwen4::VulkanOutput>> = None;
            batch.extend(draft.propose(self.model.trunk(), bonus, n, &self.pool, head)?);
            self.verify_qwen4_mtp(&mut draft, batch)
        })();
        self.qwen4_draft = Some(draft);
        result
    }

    fn verify_qwen4_mtp(
        &mut self,
        draft: &mut Qwen4DraftState,
        batch: Vec<u32>,
    ) -> Result<MtpStep, String> {
        let base = self.processed_tokens;
        self.save_mtp_state();
        // The device's recurrent state advances over every drafted row, and
        // it cannot be truncated the way the KV cache can. The shadow is
        // the copy the rollback puts back.
        #[cfg(feature = "vulkan")]
        self.device_shadow_recurrent_state()?;
        let target = self.scratch.qwen4.as_ref().unwrap();
        let ple_len = target.ple_tokens.len();
        let ple_state = target.ple_conv_state.clone();
        let positions = (base..base + batch.len())
            .map(|p| [p, p, p, 0])
            .collect::<Vec<_>>();
        let rewind = |session: &mut Self| -> Result<(), String> {
            session.restore_mtp_state();
            // The device's state goes back before the replay runs over the
            // accepted rows: the replay advances it again.
            #[cfg(feature = "vulkan")]
            session.device_restore_recurrent_state()?;
            let target = session.scratch.qwen4.as_mut().unwrap();
            target.ple_tokens.truncate(ple_len);
            target.ple_conv_state.copy_from_slice(&ple_state);
            session.processed_tokens = base;
            session.next_position = base;
            session.last_step_tokens = 0;
            // Main KV & QSA are indexed writes, not recurrent state. Slot rows
            // >= base are invisible and overwritten on replay or later append.
            Ok(())
        };
        let outcome = (|| {
            let last = self.step_with_tokens(&batch, &positions)?;
            let mut accepted = 0;
            // Intermediate verifier rows are projected on CPU, just like the
            // draft. A Qwen4 hybrid GPU head is optional for the final row.
            let _cpu = crate::compute::ComputePolicy::Cpu.cpu_scope();
            for (row, &candidate) in batch[1..].iter().enumerate() {
                let width = self.model.trunk().config.n_embd;
                if self.scratch.normed_buf[row * width..(row + 1) * width]
                    .iter()
                    .any(|v| !v.is_finite())
                {
                    return Err("Qwen4 verifier produced a non-finite hidden row".into());
                }
                let logits = self.logits_row(row)?;
                #[cfg(feature = "parity-trace")]
                if crate::parity_trace::enabled("qwen4.mtp_verify_logits") {
                    crate::parity_trace::report(crate::parity_trace::checkpoint_at(
                        "qwen4.mtp_verify_logits",
                        None,
                        Some(base + row),
                        &[1, logits.len()],
                        &logits,
                    ));
                }
                if logits.iter().any(|v| !v.is_finite()) {
                    return Err("Qwen4 verifier produced non-finite logits".into());
                }
                if argmax(&logits) as u32 != candidate {
                    break;
                }
                accepted += 1;
            }
            let keep = accepted + 1;
            let next = if keep < batch.len() {
                rewind(self)?;
                // Replay from the committed prefix, including PLE token IDs.
                argmax(&self.step_with_tokens(&batch[..keep], &positions[..keep])?) as u32
            } else {
                argmax(&last) as u32
            };
            let width = draft.pending.len();
            let target = &self.scratch.qwen4.as_ref().unwrap().hc_res[..keep * width];
            draft.catch_up(self.model.trunk(), &batch[..keep], target, &self.pool)?;
            Ok(MtpStep {
                tokens: batch[..keep].to_vec(),
                next,
                accepted,
                drafted: batch.len() - 1,
            })
        })();
        if outcome.is_err() {
            // The round failed, so the state it advanced has to go back
            // too. The failure is the one worth reporting.
            if let Err(error) = rewind(self) {
                eprintln!("[qwen4 mtp] the rollback failed: {error}");
            }
        }
        outcome
    }

    /// Copy the device's recurrent state into its shadow.
    ///
    /// The verification advances the state over every drafted row, and the
    /// state cannot be truncated the way the KV cache can. The shadow is
    /// the copy the rollback puts back, and it lives on the device: the
    /// state is 67 MB a token.
    #[cfg(feature = "vulkan")]
    fn device_shadow_recurrent_state(&mut self) -> Result<(), String> {
        let Some(chain) = self
            .scratch
            .qwen4
            .as_mut()
            .and_then(|q| q.vulkan_chain.as_mut())
        else {
            return Ok(());
        };
        chain.shadow_recurrent_state()
    }

    /// Put the device's recurrent state back from its shadow.
    ///
    /// The rows that were committed on top of the shadow have to be
    /// replayed over the recurrent layers afterwards: the state update
    /// consumes nothing but the layers' projections.
    #[cfg(feature = "vulkan")]
    fn device_restore_recurrent_state(&mut self) -> Result<(), String> {
        let Some(chain) = self
            .scratch
            .qwen4
            .as_mut()
            .and_then(|q| q.vulkan_chain.as_mut())
        else {
            return Ok(());
        };
        chain.restore_recurrent_state()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ComputePolicy;
    use crate::models::qwen35::trunk::tests::tiny_qwen4_mtp_model;
    use std::sync::Arc;

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        assert!(
            a.iter().zip(b).all(|(&a, &b)| (a - b).abs() < 1e-4),
            "{a:?} vs {b:?}"
        );
    }

    fn pos(i: usize) -> [usize; 4] {
        [i, i, i, 0]
    }

    #[test]
    fn qwen4_mtp_rejected_suffix_replays_ple_and_pooled_keys() {
        let prompt = [1, 5, 7]; // EOS resets the PLE n-gram before generation.
        let positions = [pos(0), pos(1), pos(2)];
        let pool = Arc::new(ComputePool::new(1));
        for take in 0..=2 {
            let mut a = tiny_qwen4_mtp_model();
            let mut b = tiny_qwen4_mtp_model();
            let mut test =
                HybridSession::new_with_compute(&mut a, 12, 4, pool.clone(), ComputePolicy::Cpu)
                    .unwrap();
            let mut plain =
                HybridSession::new_with_compute(&mut b, 12, 2, pool.clone(), ComputePolicy::Cpu)
                    .unwrap();
            let logits = test.prefill_with_mtp(&prompt, &positions).unwrap();
            let expected = plain.prefill_with_mtp(&prompt, &positions).unwrap();
            close(&logits, &expected);
            let bonus = argmax(&logits) as u32;
            let mut batch = vec![bonus];
            let mut fresh = plain.qwen4_draft.take().unwrap();
            let mut next = bonus;
            for i in 0..=take {
                let logits = plain.step_with_tokens(&[next], &[pos(3 + i)]).unwrap();
                let target = &plain.scratch.qwen4.as_ref().unwrap().hc_res[..fresh.pending.len()];
                fresh
                    .catch_up(plain.model.trunk(), &[next], target, &pool)
                    .unwrap();
                next = argmax(&logits) as u32;
                if i < take {
                    batch.push(next);
                }
            }
            // At take=1 this wrong suffix completes pool [4,5] on the
            // target. The accepted prefix ends at 4, so appending position 5
            // must recompute the pool with the corrected token and carry.
            if take < 2 {
                batch.push((next + 1) % 8);
            }
            if take == 0 {
                // A failed target chunk must not advance the draft cursor or
                // change its committed carry; the subsequent retry is safe.
                test.fail_cpu_chunk_after_row_for_test(0);
                let pending = test.qwen4_draft.as_ref().unwrap().pending.clone();
                assert!(test.qwen4_mtp_round(bonus, 1).is_err());
                assert_eq!(test.processed_tokens(), 3);
                let state = test.qwen4_draft.as_ref().unwrap();
                assert_eq!(state.committed, 3);
                close(&state.pending, &pending);
            }
            let mut draft = test.qwen4_draft.take().unwrap();
            draft
                .propose(test.model.trunk(), bonus, batch.len() - 1, &pool, None)
                .unwrap();
            let verified = test.verify_qwen4_mtp(&mut draft, batch).unwrap();
            assert_eq!(verified.accepted, take);
            assert_eq!(verified.next, next);
            let after = 4 + take;
            assert_eq!(test.processed_tokens(), after);
            assert_eq!(draft.committed, after);
            assert_eq!(
                test.scratch.qwen4.as_ref().unwrap().ple_tokens,
                plain.scratch.qwen4.as_ref().unwrap().ple_tokens
            );
            close(&draft.pending, &fresh.pending);
            let d1 = test
                .model
                .trunk()
                .forward_qwen4_mtp(
                    next,
                    &draft.pending,
                    after,
                    &mut draft.kv,
                    &mut draft.scratch,
                    &pool,
                    true,
                    None,
                )
                .unwrap()
                .unwrap();
            let d2 = plain
                .model
                .trunk()
                .forward_qwen4_mtp(
                    next,
                    &fresh.pending,
                    after,
                    &mut fresh.kv,
                    &mut fresh.scratch,
                    &pool,
                    true,
                    None,
                )
                .unwrap()
                .unwrap();
            close(&d1.hidden, &d2.hidden);
            close(&d1.logits, &d2.logits);
            let a = test.step_with_tokens(&[next], &[pos(after)]).unwrap();
            let b = plain.step_with_tokens(&[next], &[pos(after)]).unwrap();
            close(&a, &b);
        }
    }

    #[test]
    fn qwen4_mtp_cache_only_replay_matches_full_attention_over_sparse_rows() {
        let model = tiny_qwen4_mtp_model();
        let trunk = model.trunk();
        let pool = ComputePool::new(1);
        let mut full = Qwen4DraftState::new(trunk, 8);
        let mut replay = Qwen4DraftState::new(trunk, 8);
        let hidden = |position: usize| {
            (0..8)
                .map(|lane| ((lane * 3 + position * 5) % 13) as f32 * 0.04 - 0.2)
                .collect::<Vec<_>>()
        };
        // Runs above the tiny draft's two-row selection budget and overwrites
        // a pool containing uncommitted keys before the final proposal.
        for (position, token) in [(0, 1), (1, 5), (2, 7), (3, 2), (3, 6), (4, 3)] {
            let state = hidden(position);
            assert!(trunk
                .forward_qwen4_mtp(
                    token,
                    &state,
                    position,
                    &mut full.kv,
                    &mut full.scratch,
                    &pool,
                    true,
                    None
                )
                .unwrap()
                .is_some());
            assert!(trunk
                .forward_qwen4_mtp(
                    token,
                    &state,
                    position,
                    &mut replay.kv,
                    &mut replay.scratch,
                    &pool,
                    false,
                    None
                )
                .unwrap()
                .is_none());
        }
        let (KvCache::F32(a), KvCache::F32(b)) = (&full.kv, &replay.kv) else {
            panic!("requires F32 KV")
        };
        close(&a.k, &b.k);
        close(&a.v, &b.v);
        let final_hidden = hidden(5);
        let eval = |d: &mut Qwen4DraftState| {
            trunk
                .forward_qwen4_mtp(
                    6,
                    &final_hidden,
                    5,
                    &mut d.kv,
                    &mut d.scratch,
                    &pool,
                    true,
                    None,
                )
                .unwrap()
                .unwrap()
        };
        let a = eval(&mut full);
        let b = eval(&mut replay);
        close(&a.hidden, &b.hidden);
        close(&a.logits, &b.logits);
        assert_eq!(argmax(&a.logits), argmax(&b.logits));
    }

    #[test]
    fn qwen4_mtp_batch_one_clamps_and_reset_rebuilds_draft() {
        let pool = Arc::new(ComputePool::new(1));
        let mut model = tiny_qwen4_mtp_model();
        let mut session =
            HybridSession::new_with_compute(&mut model, 5, 1, pool, ComputePolicy::Cpu).unwrap();
        let prompt = [1, 5, 7];
        let positions = [pos(0), pos(1), pos(2)];
        let a = session.mtp_generate(&prompt, &positions, 2, 3).unwrap();
        assert_eq!((a.tokens.len(), a.rounds, a.drafted), (2, 2, 0));
        assert_eq!(session.processed_tokens(), 5);
        session.reset();
        assert!(session.qwen4_draft.is_none());
        assert!(session
            .prefill_with_mtp(&[1, 5], &[pos(0), pos(2)])
            .is_err());
        assert_eq!(session.processed_tokens(), 0);
        assert_eq!(a, session.mtp_generate(&prompt, &positions, 2, 3).unwrap());
    }
}
