//! Semantic conditioning and the 20-layer Llama audio-code generator.
use super::*;
use crate::compute::ComputePolicy;
use crate::core::scratchpad::KvFormat;
use crate::models::llama::trunk::LlamaSession;
use crate::ops::{
    argmax, dot_f32, relu_inplace, sample_top_k, sample_top_k_draw, vec_scaled_add_inplace,
};
use rand::SeedableRng;

const D: usize = 768;
const TEXT: usize = 152064;
const CODES: usize = 6562;
const EOS: usize = CODES - 1;
const CONTEXT: usize = 4096;
const TEXT_EOS: u32 = 151692;
const AUDIO_BOS: u32 = 151687;

pub(super) fn validate(model: &Speech) -> Result<()> {
    use GGMLType::{F16, F32};
    let s = model.tts.as_ref();
    check_arch(s, "llama")?;
    for (field, expected) in [
        ("block_count", 20),
        ("embedding_length", D),
        ("feed_forward_length", 3072),
        ("attention.head_count", 12),
        ("attention.head_count_kv", 12),
        ("context_length", CONTEXT),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("rope.dimension_count", 64),
        ("vocab_size", TEXT + CODES),
    ] {
        if s.metadata(&format!("llama.{field}"))
            .and_then(|v| v.to_u64())
            != Some(expected as u64)
        {
            return Err(format!("Invalid MiniCPM-o TTS llama.{field}"));
        }
    }
    for (field, value) in [
        ("rope.freq_base", 10000f32),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        if s.metadata(&format!("llama.{field}"))
            .and_then(|v| v.to_f64())
            .map(|n| n as f32)
            != Some(value)
        {
            return Err(format!("Invalid MiniCPM-o TTS llama.{field}"));
        }
    }
    for (key, shape, ty) in [
        ("token_embd", &[768, 158626][..], F16),
        ("emb_text", &[768, 152064], F32),
        ("emb_code.0", &[768, 6562], F32),
        ("head_code.0", &[6562, 768], F32),
        ("output_norm", &[768], F32),
        ("projector_semantic.linear1", &[4096, 768], F32),
        ("projector_semantic.linear2", &[768, 768], F32),
    ] {
        check_shape(s, &format!("{key}.weight"), shape, ty)?;
    }
    for layer in 1..=2 {
        check_shape(
            s,
            &format!("projector_semantic.linear{layer}.bias"),
            &[768],
            F32,
        )?;
    }
    // The shared Llama loader expects a complete, already checked trunk.
    for i in 0..20 {
        for (key, shape, ty) in [
            ("attn_norm", &[768][..], F32),
            ("ffn_norm", &[768], F32),
            ("attn_q", &[768, 768], F16),
            ("attn_k", &[768, 768], F16),
            ("attn_v", &[768, 768], F16),
            ("attn_output", &[768, 768], F16),
            ("ffn_gate", &[768, 3072], F16),
            ("ffn_up", &[768, 3072], F16),
            ("ffn_down", &[3072, 768], F16),
        ] {
            check_shape(s, &format!("blk.{i}.{key}.weight"), shape, ty)?;
        }
    }
    Ok(())
}

pub struct Talker<'a> {
    model: &'a Speech,
    decoder: LlamaSession<'a>,
    text: Linear<'a>,
    code: Linear<'a>,
    head: &'a [f32],
    rng: rand::rngs::StdRng,
}

impl<'a> Talker<'a> {
    pub fn new(model: &'a Speech, seed: u64) -> Result<Self> {
        let s = model.tts.as_ref();
        // The Llama embedding-input API exports hidden states on host.
        let decoder = LlamaSession::from_source_with_compute(
            s,
            model.pool.n_threads(),
            KvFormat::F32,
            CONTEXT,
            1,
            ComputePolicy::Cpu,
        )?;
        let text = Linear::from_source(s, "emb_text.weight", None, D, TEXT)?;
        let code = Linear::from_source(s, "emb_code.0.weight", None, D, CODES)?;
        let head = bytemuck::try_cast_slice(
            s.tensor_slice("head_code.0.weight")
                .ok_or("Missing TTS code head")?,
        )
        .map_err(|_| "Invalid TTS output alignment")?;
        Ok(Self {
            model,
            decoder,
            text,
            code,
            head,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
        })
    }

    pub fn reset(&mut self) {
        self.decoder.reset()
    }

    fn condition(&self, ids: &[u32], hidden: &[f32], duplex: bool) -> Result<Vec<f32>> {
        if ids.len() > CONTEXT
            || hidden.len() != ids.len() * 4096
            || ids.iter().any(|&id| id as usize >= TEXT)
        {
            return Err("Invalid MiniCPM-o TTS text/hidden rows".into());
        }
        let net = self.model.net(&self.model.tts);
        let mut output = Vec::with_capacity((ids.len() + 2) * D);
        if !ids.is_empty() {
            let mut x = net.linear("projector_semantic.linear1", hidden, 4096, D)?;
            relu_inplace(&mut x);
            let projected = net.linear("projector_semantic.linear2", &x, D, D)?;
            for (&id, row) in ids.iter().zip(projected.chunks_exact(D)) {
                let start = output.len();
                output.resize(start + D, 0.);
                let y = &mut output[start..];
                self.text.embedding_lookup(id, y)?;
                let scale = dot_f32(row, row, D).sqrt().max(1e-12).recip();
                vec_scaled_add_inplace(scale, row, y);
            }
        }
        for &id in if duplex {
            &[AUDIO_BOS][..]
        } else {
            &[TEXT_EOS, AUDIO_BOS]
        } {
            let start = output.len();
            output.resize(start + D, 0.);
            self.text.embedding_lookup(id, &mut output[start..])?;
        }
        Ok(output)
    }

    fn logits(&self) -> Result<Vec<f32>> {
        // OpenBMB stores the fused, weight-normalized head transposed.
        let mut scores = vec![0.; CODES];
        for (&v, row) in self
            .decoder
            .last_hidden()
            .iter()
            .zip(self.head.chunks_exact(CODES))
        {
            vec_scaled_add_inplace(v, row, &mut scores);
        }
        if scores.iter().any(|x| !x.is_finite()) {
            return Err("Invalid MiniCPM-o speech logits".into());
        }
        Ok(scores)
    }

    /// Duplex caches all 25 emitted codes and skips the discarded 26th prediction.
    /// Limit EOS suppression for very short requests to avoid filling two seconds with extra words.
    pub(in crate::models::minicpmo) fn generate(
        &mut self,
        ids: &[u32],
        hidden: &[f32],
        duplex_end: Option<bool>,
        temperature: f32,
        max_codes: usize,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[u32]) -> Result<()>,
    ) -> Result<usize> {
        if max_codes == 0 || max_codes > 2048 || !temperature.is_finite() || temperature < 0. {
            return Err("Invalid MiniCPM-o speech token budget or temperature".into());
        }
        let duplex = duplex_end.is_some();
        let min = match duplex_end {
            None => (ids.len() * 5).min(50),
            Some(false) if self.decoder.seq_len != 0 => CHUNK,
            _ => 0,
        };
        let condition = self.condition(ids, hidden, duplex)?;
        if self.decoder.seq_len + condition.len() / D + max_codes > CONTEXT {
            return Err("MiniCPM-o TTS context exhausted".into());
        }
        for row in condition.chunks_exact(D) {
            check_cancel(cancel)?;
            self.decoder.forward_embedding(row)?;
        }
        let mut history = Vec::new();
        let mut row = [0.; D];
        for i in 0..max_codes {
            check_cancel(cancel)?;
            let mut logits = self.logits()?;
            if i < min {
                logits[EOS] = f32::NEG_INFINITY
            }
            // Preserve the frequency penalty in the greedy limit as well.
            for &prev in history.iter().rev().take(16) {
                let v: &mut f32 = &mut logits[prev as usize];
                if *v < 0. {
                    *v *= 1.05
                } else {
                    *v /= 1.05
                }
            }
            let token = if temperature < f32::EPSILON {
                argmax(&logits)
            } else {
                for logit in &mut logits {
                    *logit /= temperature;
                }
                // generate_chunk only applies the repetition processor.
                // generate also filters after (but not on) the BOS step.
                if duplex || i == 0 {
                    sample_top_k_draw(&logits, CODES, &mut self.rng)
                } else {
                    let mut options = sample_top_k(&logits, CODES);
                    super::super::conversation::draw(&mut options, 0.85, 3, 25, &mut self.rng)
                }
            };
            if token == EOS {
                break;
            }
            history.push(token as u32);
            emit(&[token as u32])?;
            if duplex || i + 1 < max_codes {
                self.code.embedding_lookup(token as u32, &mut row)?;
                self.decoder.forward_embedding(&row)?;
            }
        }
        Ok(history.len())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::*;
    use super::*;

    #[test]
    #[ignore = "requires the official TTS GGUF and original Llama oracle"]
    fn talker_oracle() {
        let _scope = compute();
        let model = model();
        let hidden = fixture("llm_hidden");
        Talker::check_speech(&model, &hidden, true);
        // Duplex omits text EOS and carries both text and audio rows into the next unit.
        let mut talker = Talker::new(&model, 17).unwrap();
        let mut position = 0;
        for (i, ids) in [[9707, 11], [1879, 0]].iter().enumerate() {
            let width = ids.len() * 4096;
            let rows = &hidden[i * width..][..width];
            let mut actual = vec![];
            talker
                .generate(ids, rows, Some(false), 0., CHUNK, &|| false, &mut |block| {
                    actual.extend_from_slice(block);
                    Ok(())
                })
                .unwrap();
            let expected: Vec<_> = fixture(&format!("duplex_ids{i}"))
                .iter()
                .map(|&x| x as u32)
                .collect();
            eprintln!("duplex codes {i} {actual:?}");
            assert_eq!(actual, expected);
            position += ids.len() + 1 + expected.len();
            assert_eq!(talker.decoder.seq_len, position);
        }
    }

    impl Talker<'_> {
        pub(in crate::models::minicpmo) fn check_speech(
            model: &Speech,
            hidden: &[f32],
            isolated: bool,
        ) {
            let mut decoder = Talker::new(model, 17).unwrap();
            let ids = [9707, 11, 1879, 0];
            let condition = decoder.condition(&ids, hidden, false).unwrap();
            if !isolated {
                // Check the normalized projection separately from the much larger text embedding.
                let mut semantic = condition[..ids.len() * D].to_vec();
                let mut text = [0.; D];
                for (row, id) in semantic.chunks_exact_mut(D).zip(ids) {
                    decoder.text.embedding_lookup(id, &mut text).unwrap();
                    vec_scaled_add_inplace(-1., &text, row);
                }
                compare("semantic", &semantic, 0.05);
            }
            compare("condition", &condition, if isolated { 0.001 } else { 0.05 });
            if isolated {
                let head: Vec<_> = (0..CODES)
                    .flat_map(|i| decoder.head.iter().skip(i).step_by(CODES).copied())
                    .collect();
                compare("original_head", &head, 0.01);
            }
            for row in condition.chunks_exact(D) {
                decoder.decoder.forward_embedding(row).unwrap()
            }
            compare("talker_hidden", decoder.decoder.last_hidden(), 0.05);
            let expected: Vec<_> = fixture("talker_ids").iter().map(|v| *v as u32).collect();
            assert_eq!(expected.len(), 16);
            // Teacher forcing keeps every logit comparison on the same prefix
            // even if quantization flips the first two candidates.
            let mut steps = Vec::with_capacity(expected.len() * CODES);
            let mut row = [0.; D];
            for &id in &expected {
                steps.extend(decoder.logits().unwrap());
                decoder.code.embedding_lookup(id, &mut row).unwrap();
                decoder.decoder.forward_embedding(&row).unwrap();
            }
            compare("talker_logits", &steps[..CODES], 0.05);
            compare("talker_steps", &steps, 0.05);
            decoder.reset();
            let mut codes = vec![];
            let start = std::time::Instant::now();
            decoder
                .generate(&ids, hidden, None, 0., 16, &|| false, &mut |x| {
                    codes.extend_from_slice(x);
                    Ok(())
                })
                .unwrap();
            eprintln!("talker seconds {}", start.elapsed().as_secs_f64());
            assert_eq!(codes.len(), expected.len());
            eprintln!("greedy speech codes {codes:?}");
            if isolated {
                assert_eq!(codes, expected);
            } else if codes != expected {
                eprintln!("free-running reference {expected:?}");
                let step = codes
                    .iter()
                    .zip(&expected)
                    .position(|(a, b)| a != b)
                    .unwrap();
                let a = codes[step] as usize;
                let b = expected[step] as usize;
                let range = step * CODES..(step + 1) * CODES;
                let logits = &fixture("talker_steps")[range.clone()];
                let actual = &steps[range];
                eprintln!(
                    "first split at {step}: oracle={:?}, actual={:?}",
                    [logits[a], logits[b]],
                    [actual[a], actual[b]]
                );
                // The pinned Q8 language run swaps the two leading codes on BOS.
                // Fail on any other split. The isolated TTS check stays exact.
                assert_eq!((step, a, b), (0, 770, 1490));
                for row in [logits, actual] {
                    let top = sample_top_k(row, 2);
                    assert!(top.iter().all(|&(id, _)| id == a || id == b));
                }
            }
        }
    }
}
