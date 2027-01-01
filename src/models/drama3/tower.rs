//! The 4 shared layers and 9 code heads attend across *time*. Position p
//! holds the current backbone hidden state and a label from position p+1.
use super::{norm, Attention, Config, Frame, Options, Weights};
use crate::ops;
use rand::{rngs::StdRng, Rng};

const EMBED: &str = "audio_decoder.codebook_embeddings.weight";

pub(super) fn embed(w: &Weights, frame: &Frame) -> Vec<f32> {
    let mut x = w.row(
        "model.language_model.embed_tokens.weight",
        frame.token as usize,
    );
    if let Some(codes) = frame.codes {
        let extra = w.row(EMBED, 4096 + codes[1] as usize);
        ops::vec_mad_f32(&mut x, &extra, 1.);
        ops::vec_scale_f32(&mut x, std::f32::consts::FRAC_1_SQRT_2);
    }
    x
}

pub(super) struct Tower {
    layers: Vec<Layer>,
}
struct Layer {
    prefix: String,
    shared: bool,
    position: usize,
    attn: Attention,
}

impl Layer {
    fn step(
        &mut self,
        w: &Weights,
        c: &Config,
        h: &[f32],
        input: &Frame,
        label: Option<&[u32; 10]>,
        pos: usize,
    ) -> Vec<f32> {
        let p = &self.prefix;
        let eps = c.audio_decoder_config.norm_eps;
        let (key, j) = if self.shared {
            ("semantic_embedding", 0)
        } else {
            ("codebook_embedding", self.position)
        };
        let mut e = match label {
            Some(codes) => w.row(&format!("{p}.{key}.weight"), codes[j] as usize),
            None => vec![0.; h.len()],
        };
        if self.shared && self.position == 0 {
            if let Some(current) = input.codes {
                let mut unseen = vec![0.; h.len()];
                for (i, &code) in current.iter().enumerate().skip(2) {
                    ops::vec_mad_f32(&mut unseen, &w.row(EMBED, 4096 * i + code as usize), 1.);
                }
                ops::vec_mad_f32(&mut e, &unseen, 1.);
            }
        }
        let normalize =
            |x: &[f32], suffix: &str| norm(x, &w.vector(&format!("{p}.{suffix}.weight")), eps);
        let mut z = normalize(&e, "enorm");
        z.extend(normalize(h, "hnorm"));
        let mut residual = w.linear(&format!("{p}.eh_proj.weight"), &z);
        let tr = format!("{p}.transformer_layer");
        let x = normalize(&residual, "transformer_layer.attention_norm");
        let output = self
            .attn
            .step(w, &format!("{tr}.attention"), &x, pos, c, true);
        ops::vec_mad_f32(&mut residual, &output, 1.);
        let x = normalize(&residual, "transformer_layer.ffn_norm");
        let gate = w.linear(&format!("{tr}.feed_forward.w1.weight"), &x);
        let mut up = w.linear(&format!("{tr}.feed_forward.w3.weight"), &x);
        ops::silu_mul_inplace(&gate, &mut up);
        let update = w.linear(&format!("{tr}.feed_forward.w2.weight"), &up);
        ops::vec_mad_f32(&mut residual, &update, 1.);
        normalize(&residual, "final_layernorm")
    }
}

impl Tower {
    pub(super) fn new(c: &Config) -> Self {
        let mut layers = Vec::new();
        for (name, n, shared) in [
            (
                "audio_decoder_mtp_shared",
                c.audio_decoder_config.shared_enrichment_layers,
                true,
            ),
            ("audio_decoder_mtp", 9, false),
        ] {
            layers.extend((0..n).map(|position| Layer {
                prefix: format!("{name}.layers.{position}"),
                shared,
                position,
                attn: Attention::default(),
            }));
        }
        Self { layers }
    }

    pub(super) fn prefill(
        &mut self,
        w: &Weights,
        c: &Config,
        rows: &mut [Vec<f32>],
        prompt: &[Frame],
    ) {
        // Layer-major order keeps one set of weights resident during prefill.
        for layer in &mut self.layers {
            for (pos, x) in rows.iter_mut().enumerate() {
                *x = layer.step(w, c, x, &prompt[pos], prompt[pos + 1].codes.as_ref(), pos);
            }
        }
    }

    pub(super) fn decode(
        &mut self,
        ctx: &mut Decode<'_>,
        mut hidden: Vec<f32>,
        frame: &Frame,
        pos: usize,
        c0: u32,
        mut observe: impl FnMut(usize, &[f32]),
    ) -> Result<[u32; 10], String> {
        let mut codes = [0; 10];
        codes[0] = c0;
        for layer in &mut self.layers {
            hidden = layer.step(ctx.weights, ctx.config, &hidden, frame, Some(&codes), pos);
            if !layer.shared {
                let i = layer.position;
                let logits = ctx
                    .weights
                    .linear(&format!("audio_decoder_mtp.heads.{i}.weight"), &hidden);
                observe(i, &logits[..1024]);
                codes[i + 1] = sample(&logits, 1024, ctx.opts, ctx.rng)? as u32;
            }
        }
        Ok(codes)
    }
}

pub(super) struct Decode<'a> {
    pub weights: &'a Weights,
    pub config: &'a Config,
    pub opts: &'a Options,
    pub rng: &'a mut StdRng,
}

// Rank over the full head before masking unused DAC entries. Keep the best
// legal column even when the nucleus cutoff drops all legal candidates.
pub(super) fn sample(
    logits: &[f32],
    legal: usize,
    opts: &Options,
    rng: &mut StdRng,
) -> Result<usize, String> {
    if logits.iter().any(|x| !x.is_finite()) {
        return Err("Drama 3: non-finite logits".into());
    }
    let best = (0..legal)
        .reduce(|a, b| if logits[b] > logits[a] { b } else { a })
        .unwrap();
    if opts.temperature == 0. || opts.top_k == 1 {
        return Ok(best);
    }
    let mut order: Vec<_> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let mut prob: Vec<_> = order
        .iter()
        .map(|&i| (logits[i] - logits[order[0]]) / opts.temperature.max(1e-5))
        .collect();
    ops::softmax_inplace(&mut prob);
    let mut cumulative = 0.;
    let mut keep = Vec::new();
    for (rank, (i, p)) in order.into_iter().zip(prob).enumerate() {
        cumulative += p;
        if rank >= opts.top_k || (opts.top_p < 1. && cumulative > opts.top_p) {
            break;
        }
        if i < legal {
            keep.push((i, p));
        }
    }
    let mut sample = rng.gen::<f32>() * keep.iter().map(|entry| entry.1).sum::<f32>();
    for (i, p) in keep {
        sample -= p;
        if sample < 0. {
            return Ok(i);
        }
    }
    Ok(best)
}
