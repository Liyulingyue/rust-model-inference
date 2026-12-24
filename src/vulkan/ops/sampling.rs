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

#[cfg(all(test, target_endian = "little"))]
#[test]
#[ignore = "requires a Vulkan device"]
fn device_sampling_handles_tail_tokens_and_repetition() {
    use crate::vulkan::ops::{
        f32_region, DeviceSampling, Qwen3Ops, RepetitionUpdate, SamplingRegions, TokenCommands,
    };
    let context = crate::vulkan::leaked_test_context();
    for vocab in [1, 19, 129, 513, 2051, 130_560] {
        let mut cursor = 0;
        let logits = f32_region(&mut cursor, vocab).unwrap();
        let output = f32_region(&mut cursor, 2).unwrap();
        let scratch = SamplingRegions::new(&mut cursor, vocab).unwrap();
        let ops = Qwen3Ops::new_with_size(context, cursor, 1).unwrap();
        let run = |values: &[f32], step: DeviceSampling, sticky: u32| {
            ops.write_f32(logits, values).unwrap();
            ops.write_f32(output, &[f32::from_bits(sticky), f32::NAN])
                .unwrap();
            let mut commands = TokenCommands::begin(context).unwrap();
            ops.record_sampling(&commands, scratch, logits, output, vocab, step)
                .unwrap();
            // The host reads what this submission writes.
            commands.host_reads_arena();
            commands.submit_and_wait().unwrap();
            let result = ops.read_f32(output, 2).unwrap();
            (result[0].to_bits(), result[1].to_bits())
        };
        let mut values: Vec<f32> = (0..vocab)
            .map(|i| ((i * 173 % 997) as f32 - 498.0) * 0.025)
            .collect();
        values[vocab - 1] = 13.0;
        let greedy = DeviceSampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            draw: 0.55,
            repetition: RepetitionUpdate::Disabled,
        };
        assert_eq!(run(&values, greedy, 0), (0, (vocab - 1) as u32));
        let top = DeviceSampling {
            temperature: 0.8,
            top_k: 1,
            ..greedy
        };
        assert_eq!(run(&values, top, 0), (0, (vocab - 1) as u32));
        if vocab == 19 {
            for (draw, top_p) in [
                (0.0, 1.0),
                (1.0 - f64::EPSILON, 1.0),
                (0.4, 1.0 - f64::EPSILON),
                (0.4, f64::MIN_POSITIVE),
            ] {
                let step = DeviceSampling {
                    temperature: 1.0,
                    draw,
                    top_p,
                    ..greedy
                };
                assert_eq!(run(&values, step, 0), (0, u32::MAX));
            }
            values.fill(-1.0);
            values[1] = -0.0;
            values[3] = 0.0;
            assert_eq!(run(&values, greedy, 0), (0, 1));
            assert_eq!(
                run(
                    &values,
                    DeviceSampling {
                        temperature: 1.0,
                        top_k: 2,
                        draw: 0.3,
                        ..greedy
                    },
                    0
                ),
                (0, 3)
            );
            // The two equal weights put this draw on the F32 CDF boundary.
            assert_eq!(
                run(
                    &values,
                    DeviceSampling {
                        temperature: 1.0,
                        top_k: 2,
                        draw: 0.5,
                        ..greedy
                    },
                    0
                ),
                (0, u32::MAX)
            );
            values[0] = 5.0;
            values[3] = 4.0;
            let penalty = |repetition| {
                run(
                    &values,
                    DeviceSampling {
                        repetition,
                        ..greedy
                    },
                    0,
                )
            };
            assert_eq!(penalty(RepetitionUpdate::Initialize), (0, 0));
            assert_eq!(
                penalty(RepetitionUpdate::Token { id: 0, factor: 2.0 }),
                (0, 3)
            );
            assert_eq!(
                penalty(RepetitionUpdate::Token { id: 3, factor: 2.0 }),
                (0, 0)
            );
            assert_eq!(
                penalty(RepetitionUpdate::Token { id: 0, factor: 4.0 }),
                (0, 3)
            );
            assert_eq!(penalty(RepetitionUpdate::Initialize), (0, 0));
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                values[18] = bad;
                assert_eq!(run(&values, greedy, 1).0, 3);
            }
        }
    }
}
