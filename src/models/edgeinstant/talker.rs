//! Stream text features into the read head and the 16 audio codebooks.
use super::net::{Decoder, Net, Result, Stack};
use crate::ops::{sampling::sample_llama_cpp, vec_add_into};
use rand::{rngs::StdRng, Rng, RngCore, SeedableRng};

pub(super) struct Talker {
    backbone: Decoder,
    rng: StdRng,
    greedy: bool,
    seen: [bool; 2048],
    previous: Option<[usize; 16]>,
    read: bool,
    ended: bool,
    frames: usize,
    pub read_tokens: usize,
    pub completed: usize,
}

impl Talker {
    pub fn new(seed: u64, greedy: bool) -> Self {
        Self {
            backbone: Decoder::new(Stack::Talker),
            rng: StdRng::seed_from_u64(seed),
            greedy,
            seen: [false; 2048],
            previous: None,
            read: true,
            ended: false,
            frames: 0,
            read_tokens: 0,
            completed: 0,
        }
    }
    pub fn needs_text(&self) -> bool {
        !self.ended && self.read
    }
    fn history(net: Net<'_>, codes: &[usize], start: usize) -> Result<Vec<f32>> {
        let mut x = vec![0.; 1024];
        for (i, &code) in codes.iter().enumerate() {
            let v = net.row(
                &format!("talker.codec_history_embeddings.{}.weight", start + i),
                code,
                2048,
                1024,
            )?;
            vec_add_into(&v, &mut x);
        }
        Ok(x)
    }

    fn draw(&mut self, mut logits: Vec<f32>, temp: f32) -> Result<usize> {
        if logits.iter().any(|x| !x.is_finite()) {
            return Err("Non-finite speech logits".into());
        }
        Ok(sample_llama_cpp(
            &mut logits,
            50,
            1.,
            if self.greedy { 0. } else { temp },
            self.rng.next_u64(),
        ))
    }

    fn residual(&mut self, net: Net<'_>, hidden: &[f32], q0: usize) -> Result<[usize; 16]> {
        let mut decoder = Decoder::new(Stack::Residual);
        let mut codes = [0; 16];
        codes[0] = q0;
        let mut next = hidden.to_vec();
        next.extend(Self::history(net, &[q0], 0)?);
        // Each group sees only the sum of the preceding group's embeddings.
        let mut start = 1;
        for (n, temp) in [(1, 0.3), (2, 0.3), (3, 0.3), (4, 0.2), (5, 0.2)] {
            let heads: Vec<_> = (start - 1..start + n - 1)
                .map(|i| (format!("talker.residual_predictor.heads.{i}"), 2048, false))
                .collect();
            let output = decoder.forward(net, next, &heads)?;
            for (row, code) in output[1024..]
                .chunks_exact(2048)
                .zip(&mut codes[start..start + n])
            {
                *code = self.draw(row.to_vec(), temp)?;
            }
            next = if start + n < 16 {
                Self::history(net, &codes[start..start + n], start)?
            } else {
                Vec::new()
            };
            start += n;
        }
        Ok(codes)
    }

    pub fn logits(
        &mut self,
        net: Net<'_>,
        feature: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let text = if !self.needs_text() {
            net.vec("talker.tts_pad", 1024)?
        } else if let Some(row) = feature {
            if row.len() != 6144 {
                return Err("Invalid Thinker feature width".into());
            }
            self.completed = self.read_tokens;
            self.read_tokens += 1;
            net.linear("talker.text_embedding.proj", row, 6144, 1024, true)?
        } else {
            self.ended = true;
            self.completed = self.read_tokens;
            net.vec("talker.tts_eos", 1024)?
        };
        let mut inputs = if let Some(codes) = self.previous {
            Self::history(net, &codes, 0)?
        } else {
            let mut prefix =
                crate::core::tensor::load_f32_tensor(net.s, "talker.prefix", &[1024, 9, 1])?;
            prefix.extend(net.vec("talker.codec_bos", 1024)?);
            prefix
        };
        let start = inputs.len() - 1024;
        vec_add_into(&text, &mut inputs[start..]);
        let mut hidden = self.backbone.forward(
            net,
            inputs,
            &[
                ("talker.q0_head".into(), 2048, false),
                ("talker.codec_eos_head".into(), 1, false),
                ("talker.read_head".into(), 1, true),
            ],
        )?;
        let logits = hidden.split_off(1024);
        Ok((hidden, logits))
    }

    pub fn advance(
        &mut self,
        net: Net<'_>,
        feature: Option<&[f32]>,
    ) -> Result<Option<[usize; 16]>> {
        if self.frames >= 1536 {
            return Err("EdgeInstant speech exceeded 1536 frames before EOS".into());
        }
        let (hidden, mut logits) = self.logits(net, feature)?;
        let read = logits.pop().unwrap();
        if !read.is_finite() {
            return Err("Non-finite Talker read logit".into());
        }
        self.read = if self.greedy {
            read > 0.
        } else {
            self.rng.gen_range(0.0..1.0) < 1.0 / (1.0 + (-read).exp())
        };
        for (logit, &seen) in logits.iter_mut().zip(&self.seen) {
            if seen {
                *logit = if *logit < 0. {
                    *logit * 1.05
                } else {
                    *logit / 1.05
                };
            }
        }
        if !self.ended {
            logits.pop();
        }
        let code = self.draw(logits, 0.9)?;
        if code == 2048 {
            return Ok(None);
        }
        self.seen[code] = true;
        let codes = self.residual(net, &hidden, code)?;
        self.previous = Some(codes);
        self.frames += 1;
        Ok(Some(codes))
    }
}
