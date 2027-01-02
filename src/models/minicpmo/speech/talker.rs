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
const CODES: usize = 6562;
const EOS: usize = CODES - 1;
const CONTEXT: usize = 4096;

#[derive(Clone, Copy)]
struct Spec {
    text: usize,
    text_eos: u32,
    audio_bos: u32,
    hidden: usize,
    vocab: usize,
    text_ty: GGMLType,
    code_ty: GGMLType,
    head_ty: GGMLType,
    proj_ty: GGMLType,
}

fn spec(version: Version) -> Spec {
    use GGMLType::{F16, F32};
    match version {
        Version::V45 => Spec {
            text: 152064,
            text_eos: 151692,
            audio_bos: 151687,
            hidden: 4096,
            vocab: 152064 + CODES,
            text_ty: F32,
            code_ty: F32,
            head_ty: F32,
            proj_ty: F32,
        },
        Version::V55 => Spec {
            text: 248144,
            text_eos: 248101,
            audio_bos: 248100,
            hidden: 2048,
            vocab: 32000,
            text_ty: F16,
            code_ty: F16,
            head_ty: F16,
            proj_ty: F16,
        },
    }
}

pub(super) fn validate(model: &Speech, version: Version) -> Result<()> {
    use GGMLType::{F16, F32};
    let spec = spec(version);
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
        ("vocab_size", spec.vocab),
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
    let head_shape: &[u64] = match version {
        Version::V45 => &[6562, 768],
        Version::V55 => &[768, 6562],
    };
    for (key, shape, ty) in [
        ("token_embd", &[768, spec.vocab as u64][..], F16),
        ("emb_text", &[768, spec.text as u64], spec.text_ty),
        ("emb_code.0", &[768, 6562], spec.code_ty),
        ("head_code.0", head_shape, spec.head_ty),
        ("output_norm", &[768], F32),
        (
            "projector_semantic.linear1",
            &[spec.hidden as u64, 768],
            spec.proj_ty,
        ),
        ("projector_semantic.linear2", &[768, 768], spec.proj_ty),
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
    if version == Version::V55 {
        for suffix in ["weight", "bias"] {
            check_shape(s, &format!("projector_semantic_norm.{suffix}"), &[768], F32)?;
        }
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

enum Head<'a> {
    Fused(&'a [f32]),
    Linear(Linear<'a>),
}

pub struct Talker<'a> {
    model: &'a Speech,
    decoder: LlamaSession<'a>,
    text: Linear<'a>,
    code: Linear<'a>,
    head: Head<'a>,
    version: Version,
    rng: rand::rngs::StdRng,
}

impl<'a> Talker<'a> {
    pub fn new(model: &'a Speech, seed: u64) -> Result<Self> {
        let version = model.version()?;
        let spec = spec(version);
        let s = model.tts.as_ref();
        // The Llama embedding-input API exports hidden states on host.
        let decoder = LlamaSession::from_source_embedding_only(
            s,
            model.pool.n_threads(),
            KvFormat::F32,
            CONTEXT,
            1,
            ComputePolicy::Cpu,
        )?;
        let text = Linear::from_source(s, "emb_text.weight", None, D, spec.text)?;
        let code = Linear::from_source(s, "emb_code.0.weight", None, D, CODES)?;
        let head = match version {
            Version::V45 => Head::Fused(
                bytemuck::try_cast_slice(
                    s.tensor_slice("head_code.0.weight")
                        .ok_or("Missing TTS code head")?,
                )
                .map_err(|_| "Invalid TTS output alignment")?,
            ),
            Version::V55 => Head::Linear(Linear::from_source(
                s,
                "head_code.0.weight",
                None,
                D,
                CODES,
            )?),
        };
        Ok(Self {
            model,
            decoder,
            text,
            code,
            head,
            version,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
        })
    }

    pub fn reset(&mut self) {
        self.decoder.reset()
    }

    fn condition(&self, ids: &[u32], hidden: &[f32], duplex_end: Option<bool>) -> Result<Vec<f32>> {
        let spec = spec(self.version);
        if ids.len() > CONTEXT
            || hidden.len() != ids.len() * spec.hidden
            || ids.iter().any(|&id| id as usize >= spec.text)
        {
            return Err("Invalid MiniCPM-o TTS text/hidden rows".into());
        }
        let net = self.model.net(&self.model.tts);
        let mut output = Vec::with_capacity((ids.len() + 2) * D);
        if !ids.is_empty() {
            let mut x = net.linear("projector_semantic.linear1", hidden, spec.hidden, D)?;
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
        let suffix: &[u32] = match (self.version, duplex_end) {
            (Version::V45, Some(_)) => &[spec.audio_bos],
            (Version::V45, None) => &[spec.text_eos, spec.audio_bos],
            (Version::V55, Some(false)) => &[spec.audio_bos],
            (Version::V55, _) => &[spec.text_eos, spec.audio_bos],
        };
        for &id in suffix {
            let start = output.len();
            output.resize(start + D, 0.);
            self.text.embedding_lookup(id, &mut output[start..])?;
        }
        Ok(output)
    }

    fn logits(&self) -> Result<Vec<f32>> {
        let scores = match &self.head {
            // 4.5 stores the fused, weight-normalized head transposed.
            Head::Fused(head) => {
                let mut scores = vec![0.; CODES];
                for (&v, row) in self
                    .decoder
                    .last_hidden()
                    .iter()
                    .zip(head.chunks_exact(CODES))
                {
                    vec_scaled_add_inplace(v, row, &mut scores);
                }
                scores
            }
            Head::Linear(head) => head.forward(&self.model.pool, self.decoder.last_hidden(), 1)?,
        };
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
            _ if self.version == Version::V55 => {
                if duplex_end == Some(false) && self.decoder.seq_len != 0 {
                    26
                } else {
                    0
                }
            }
            None => (ids.len() * 5).min(50),
            Some(false) if self.decoder.seq_len != 0 => CHUNK,
            _ => 0,
        };
        let condition = self.condition(ids, hidden, duplex_end)?;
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
                // generate_chunk only applies the repetition processor, so
                // duplex draws from the full vocabulary. Simplex generate
                // applies top-k/top-p after the BOS step.
                if i == 0 || duplex {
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
            let condition = decoder.condition(&ids, hidden, None).unwrap();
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
                let Head::Fused(head) = decoder.head else {
                    unreachable!()
                };
                let head: Vec<_> = (0..CODES)
                    .flat_map(|i| head.iter().skip(i).step_by(CODES).copied())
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
