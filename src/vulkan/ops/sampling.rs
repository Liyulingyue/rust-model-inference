//! Stable ranked and unrestricted token sampling in the decoder arena.

use super::{
    as_u32, f32_region, row_dispatch, ArenaRegion, Qwen3Ops, TokenCommands, VulkanError,
    SAMPLE_CANDIDATES, SAMPLE_MERGE, SAMPLE_PICK,
};

#[derive(Clone, Copy)]
pub(crate) struct DeviceSampling {
    pub(crate) temperature: f32,
    pub(crate) top_k: usize,
    pub(crate) top_p: f64,
    pub(crate) draw: f64,
    /// A generation starts with fresh factors and updates just the last generated ID.
    pub(crate) repetition: RepetitionUpdate,
}

#[derive(Clone, Copy)]
pub(crate) enum RepetitionUpdate {
    Disabled,
    Initialize,
    Token { id: u32, factor: f32 },
}

#[derive(Clone, Copy)]
pub(crate) struct SamplingRegions {
    factors: ArenaRegion,
    adjusted: ArenaRegion,
    order: [ArenaRegion; 2],
}

impl SamplingRegions {
    pub(crate) fn new(cursor: &mut usize, vocab: usize) -> Result<Self, VulkanError> {
        Ok(Self {
            factors: f32_region(cursor, vocab)?,
            adjusted: f32_region(cursor, vocab)?,
            order: [f32_region(cursor, vocab)?, f32_region(cursor, vocab)?],
        })
    }
}

impl Qwen3Ops<'_> {
    /// The two-word output holds a sticky error mask and a token ID. A
    /// sentinel ID means the draw is too close to an F32 CDF boundary;
    /// raw logits are retained for the request's original F64 draw.
    pub(crate) fn record_sampling(
        &self,
        commands: &TokenCommands<'_>,
        regions: SamplingRegions,
        logits: ArenaRegion,
        result: ArenaRegion,
        vocab: usize,
        step: DeviceSampling,
    ) -> Result<(), VulkanError> {
        if !(1..=i32::MAX as usize).contains(&vocab)
            || !step.temperature.is_finite()
            || step.temperature < 0.0
            || !(step.top_p > 0.0 && step.top_p <= 1.0)
            || !(0.0..1.0).contains(&step.draw)
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid device sampling parameters".into(),
            ));
        }
        let (penalty, last, factor) = match step.repetition {
            RepetitionUpdate::Disabled => (0, 0, 1.0_f32),
            RepetitionUpdate::Initialize => (1, 0, 1.0),
            RepetitionUpdate::Token { id, factor } if (id as usize) < vocab => (2, id, factor),
            _ => {
                return Err(VulkanError::UnsupportedShape(
                    "invalid repetition token".into(),
                ))
            }
        };
        let limit = if step.top_k == 0 {
            vocab
        } else {
            step.top_k.min(vocab)
        };
        let greedy = step.temperature == 0.0 || limit == 1;
        let ranked = !greedy && (limit < vocab || step.top_p < 1.0);
        // Keep the distinction between no nucleus cutoff and an F64
        // cutoff that rounds up to 1 in the shader. Zero is outside the
        // valid top_p range and requests a replay with the same draw.
        let top_p = step.top_p as f32;
        let top_p = if step.top_p < 1.0 && (top_p == 1.0 || !top_p.is_normal()) {
            0.0
        } else {
            top_p
        };
        let raw = self.f32_word(logits, vocab, "sampling logits")?;
        let scores = if penalty == 0 {
            raw
        } else {
            self.f32_word(regions.adjusted, vocab, "penalized logits")?
        };
        let mut push = [
            raw,
            scores,
            self.f32_word(regions.order[0], vocab, "sampling order")?,
            self.f32_word(regions.order[1], vocab, "sampling merge")?,
            self.f32_word(regions.factors, vocab, "repetition factors")?,
            self.f32_word(result, 2, "sampling result")?,
            as_u32(vocab, "sampling vocabulary")?,
            limit as u32,
            if greedy {
                0
            } else if ranked {
                2
            } else {
                1
            },
            step.temperature.to_bits(),
            top_p.to_bits(),
            (step.draw as f32).to_bits(),
            penalty,
            last,
            factor.to_bits(),
            128,
        ];
        let grid = row_dispatch(
            vocab.div_ceil(if ranked { 128 } else { 512 }),
            1,
            &self.context.limits,
        )?;
        self.record_linear_dispatch(
            commands,
            SAMPLE_CANDIDATES,
            self.arena_bindings,
            &push,
            grid,
        );
        if ranked {
            let mut width = 128;
            while width < vocab {
                push[15] = width as u32;
                width *= 2;
                let outputs = vocab.div_ceil(width) * limit.min(width);
                let grid = row_dispatch(outputs.div_ceil(64), 1, &self.context.limits)?;
                self.record_linear_dispatch(
                    commands,
                    SAMPLE_MERGE,
                    self.arena_bindings,
                    &push,
                    grid,
                );
                push.swap(2, 3);
            }
        }
        self.record_linear_dispatch(commands, SAMPLE_PICK, self.arena_bindings, &push, [1, 1, 1]);
        Ok(())
    }
}
