//! The H3 presentation is a sequence of separately tokenized labels, vision
//! blocks and the verbatim prompt. H3's text/video tags and Qwen M-RoPE
//! coordinates are distinct, including at vision_start and vision_end.
use super::{
    add, attention, rms, trace,
    vision::{self, Features},
    weights::Graph,
    Kind, Reference, Rotary,
};
use tokenizers::Tokenizer;

const D: usize = 5120;

#[derive(Default)]
pub(super) struct Presentation {
    pub ids: Vec<u32>,
    pub tags: Vec<usize>,
    pub(super) positions: Vec<[usize; 3]>,
    offset: usize,
    images: Vec<(usize, Features)>,
}

impl Presentation {
    fn push(&mut self, id: u32, tag: usize) {
        self.ids.push(id);
        self.tags.push(tag);
        self.positions.push([self.offset; 3]);
        self.offset += 1;
    }

    pub(super) fn text(&mut self, tokenizer: &Tokenizer, value: &str) -> Result<(), String> {
        let encoded = tokenizer.encode(value, false).map_err(|e| e.to_string())?;
        for &id in encoded.get_ids() {
            if matches!(id, 151655 | 151656) {
                return Err("H3 visual placeholders must come from a reference".into());
            }
            self.push(id, 1);
        }
        Ok(())
    }

    fn visual(&mut self, features: Features, video: bool) {
        self.push(151652, 0);
        let start = self.ids.len();
        for y in 0..features.h {
            for x in 0..features.w {
                self.ids.push(if video { 151656 } else { 151655 });
                self.tags.push(0);
                self.positions
                    .push([self.offset, self.offset + y, self.offset + x]);
            }
        }
        self.offset += features.w.max(features.h);
        self.images.push((start, features));
        self.push(151653, 0);
    }
}

pub(super) fn present(
    g: &Graph,
    tokenizer: &Tokenizer,
    refs: &[Reference],
    prompt: &str,
) -> Result<Presentation, String> {
    let mut p = Presentation::default();
    let (mut audio, mut images, mut videos) = (0, 0, 0);
    for r in refs {
        if !r.pcm.is_empty() {
            audio += 1;
            p.text(tokenizer, &format!("<Audio {audio}>: "))?;
        }
        if let Some(frames) = &r.frames {
            if r.kind == Kind::Video {
                videos += 1;
                p.text(tokenizer, &format!("<Video {videos}>: "))?;
                let samples = frames.grid()?.t.div_ceil(12);
                for j in (0..samples).step_by(2) {
                    let k = (j + 1).min(samples - 1);
                    let timestamp = (j + k) as f64 / 4.;
                    p.text(tokenizer, &format!("<{timestamp:.1} seconds>"))?;
                    let (x, h, w) = vision::patches(frames, [12 * j, 12 * k], samples)?;
                    p.visual(vision::encode(g, &x, h, w)?, true);
                }
            } else {
                images += 1;
                p.text(tokenizer, &format!("<Picture {images}>: "))?;
                let (x, h, w) = vision::patches(frames, [0, 0], 1)?;
                p.visual(vision::encode(g, &x, h, w)?, false);
            }
        }
    }
    p.text(tokenizer, prompt)?;
    if p.ids.is_empty() || p.ids.len() > 262144 {
        return Err("H3 requires 1 to 262144 conditioner tokens".into());
    }
    Ok(p)
}

/// Return hidden_states[50], *before* the final norm. Loading the LM head
/// or the remaining decoder layers would change the conditioner contract.
pub(super) fn encode(g: &Graph, p: &Presentation, layers: usize) -> Result<Vec<f32>, String> {
    let mut x = vec![0.; p.ids.len() * D];
    let embed = &g.matrices["text.embed_tokens"];
    for (&id, row) in p.ids.iter().zip(x.as_chunks_mut::<D>().0) {
        embed.embedding_lookup(id, row)?;
    }
    for (index, v) in &p.images {
        x[index * D..index * D + v.merged.len()].copy_from_slice(&v.merged);
    }
    let inv: [f32; 64] = std::array::from_fn(|i| 1. / 5e6f32.powf(i as f32 / 64.));
    let rope = Rotary::new(p.ids.len(), 64, |t, i| {
        let axis = if i < 60 { i % 3 } else { 0 };
        p.positions[t][axis] as f32 * inv[i]
    });
    for i in 0..layers {
        let prefix = format!("text.layers.{i}.");
        let mut run = g.run(&prefix, p.ids.len().min(256))?;
        let weight = |k: &str| &g.vectors[&format!("{prefix}{k}.weight")];
        let [q, k, v] = {
            let h = rms(&x, weight("input_layernorm"), 1e-6)?;
            let keys = ["q", "k", "v"].map(|name| format!("{prefix}self_attn.{name}_proj"));
            run.group(keys.each_ref().map(String::as_str), &h)?
        };
        let normalize = |x: Vec<f32>, key: &str| -> Result<Vec<f32>, String> {
            let mut x = rms(&x, weight(key), 1e-6)?;
            rope.apply(&mut x, 128);
            Ok(x)
        };
        let q = normalize(q, "self_attn.q_norm")?;
        let k = normalize(k, "self_attn.k_norm")?;
        let h = attention([q, k, v], 64, 8, 128, true)?;
        let attn = format!("{prefix}self_attn.o_proj");
        let gate = format!("{prefix}mlp.gate_proj");
        let up = format!("{prefix}mlp.up_proj");
        let down = format!("{prefix}mlp.down_proj");
        // After attention each row is independent. Do not materialize
        // two 25,600-wide activations for the entire multimodal prompt.
        let rows = run.rows();
        for (dst, src) in x.chunks_mut(rows * D).zip(h.chunks(rows * 8192)) {
            add(dst, &run.project(&attn, src)?);
            let h = rms(dst, weight("post_attention_layernorm"), 1e-6)?;
            let [gate, mut up] = run.group([&gate, &up], &h)?;
            crate::ops::silu_mul_inplace(&gate, &mut up);
            add(dst, &run.project(&down, &up)?);
        }
        if i < 3 {
            for (index, v) in &p.images {
                add(&mut x[index * D..index * D + v.deep[i].len()], &v.deep[i]);
            }
        }
        trace("h3.text.block", Some(i), &x)?;
    }
    Ok(x)
}
