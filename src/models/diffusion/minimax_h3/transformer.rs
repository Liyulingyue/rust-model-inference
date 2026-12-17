//! One three-modality DiT. No causal mask or KV cache is used in this
//! stack. Text is refined once, then participates in every joint block.
use super::{
    add,
    layout::{self, Sequence},
    rms, split_qkv, swiglu, trace,
    weights::{Graph, Run},
    Rotary, Variant,
};
use crate::ops::{
    nn::{attention_online_pooled, AttentionSpec},
    silu_inplace,
};

const D: usize = 5376;
const EPS: f32 = 1e-5;

fn self_attention(
    run: &mut Run,
    p: &str,
    x: &[f32],
    rope: Option<&Rotary>,
) -> Result<Vec<f32>, String> {
    let key = format!("{p}.attn.qkv_proj");
    let mut chunks = x.chunks(run.rows() * D);
    let mut qkv = split_qkv(&run.project(&key, chunks.next().unwrap())?, 128);
    // A full canvas has tens of thousands of rows. Only retain the split
    // heads across tiles, never an additional full interleaved QKV tensor.
    if chunks.len() > 0 {
        for head in &mut qkv {
            head.reserve(x.len() / D * 7168 - head.len());
        }
        for chunk in chunks {
            for (dst, src) in qkv
                .iter_mut()
                .zip(split_qkv(&run.project(&key, chunk)?, 128))
            {
                dst.extend(src);
            }
        }
    }
    for (v, which) in qkv[..2].iter_mut().zip(["q", "k"]) {
        *v = rms(
            v,
            &run.g.vectors[&format!("{p}.attn.{which}_norm.weight")],
            EPS,
        )?;
        if let Some(table) = rope {
            table.apply(v, 128);
        }
    }
    let h = attention_online_pooled(
        qkv,
        AttentionSpec {
            query_tokens: x.len() / D,
            key_tokens: x.len() / D,
            query_heads: 56,
            key_value_heads: 56,
            head_dim: 128,
            causal: false,
            scale: 128f64.sqrt().recip() as f32,
        },
        &run.g.pool,
    )?;
    run.project(&format!("{p}.attn.out_proj"), &h)
}

fn feed_forward(run: &mut Run, p: &str, x: &[f32]) -> Result<Vec<f32>, String> {
    let h = swiglu(run.project(&format!("{p}.mlp.fc1"), x)?, 14336);
    run.project(&format!("{p}.mlp.fc2"), &h)
}

pub(super) fn refine(g: &Graph, v: Variant, text: &[f32]) -> Result<Vec<f32>, String> {
    let rows = (text.len() / 5120).min(256);
    let key = format!("{}.condition_proj", v.name());
    let mut x = g.run(&key, rows)?.project(&key, text)?;
    let prefix = format!("{}.token_refiner", v.name());
    let mut run = g.run(&prefix, rows)?;
    for i in 0..2 {
        let p = format!("{prefix}.blocks.{i}");
        let h = rms(&x, &g.vectors[&format!("{p}.norm1.weight")], EPS)?;
        add(&mut x, &self_attention(&mut run, &p, &h, None)?);
        for dst in x.chunks_mut(run.rows() * D) {
            let h = rms(dst, &g.vectors[&format!("{p}.norm2.weight")], EPS)?;
            add(dst, &feed_forward(&mut run, &p, &h)?);
        }
    }
    let text = rms(&x, &g.vectors[&format!("{prefix}.final_norm.weight")], EPS)?;
    trace("h3.refined", None, &text)?;
    Ok(text)
}

fn time_embedding(g: &Graph, v: Variant, times: &[f32]) -> Result<Vec<f32>, String> {
    let mut x = vec![0.; times.len() * 256];
    for (row, &t) in x.as_chunks_mut::<256>().0.iter_mut().zip(times) {
        for i in 0..128 {
            let angle = t * (-10000f32.ln() * i as f32 / 128.).exp();
            (row[i + 128], row[i]) = angle.sin_cos();
        }
    }
    let p = format!("{}.time_embedder", v.name());
    let mut run = g.run(&p, times.len())?;
    let mut h = run.project(&format!("{p}.proj_in"), &x)?;
    silu_inplace(&mut h);
    let mut out = run.project(&format!("{p}.proj_out"), &h)?;
    // Every AdaLN, including the final layer, consumes the same SiLU.
    silu_inplace(&mut out);
    Ok(out)
}

fn modulate(x: &mut [f32], table: &[f32], indices: &[usize], stride: usize, offset: usize) {
    for (row, &index) in x.as_chunks_mut::<D>().0.iter_mut().zip(indices) {
        let start = (index * stride + offset) * D;
        let (shift, scale) = table[start..start + 2 * D].split_at(D);
        for ((v, &b), &s) in row.iter_mut().zip(shift).zip(scale) {
            *v = *v * (1. + s) + b;
        }
    }
}

fn gate(x: &mut [f32], h: &[f32], table: &[f32], indices: &[usize], offset: usize) {
    for ((row, delta), &index) in x
        .as_chunks_mut::<D>()
        .0
        .iter_mut()
        .zip(h.as_chunks::<D>().0)
        .zip(indices)
    {
        let start = (index * 6 + offset) * D;
        for ((v, &d), &s) in row.iter_mut().zip(delta).zip(&table[start..start + D]) {
            *v += s * d;
        }
    }
}

pub(super) struct Step {
    pub x: Vec<f32>,
    rope: Rotary,
    times: Vec<usize>,
    ada: Vec<usize>,
    temb: Vec<f32>,
    variant: Variant,
}

impl Step {
    pub fn new(
        g: &Graph,
        v: Variant,
        sequence: &Sequence,
        text: &[f32],
        t: [f32; 3],
    ) -> Result<Self, String> {
        let prefix = v.name();
        let mut x = vec![0.; sequence.tags.len() * D];
        x[..text.len()].copy_from_slice(text);
        for (name, z, indices) in [
            ("audio", &sequence.audio, &sequence.audio_indices),
            ("video", &sequence.video, &sequence.video_indices),
        ] {
            let key = format!("{prefix}.{name}_patch_proj");
            let mut run = g.run(&key, indices.len().min(256))?;
            let width = g.matrices[&key].n_in();
            for (rows, input) in indices.chunks(run.rows()).zip(z.chunks(run.rows() * width)) {
                let embeds = run.project(&key, input)?;
                for (&i, src) in rows.iter().zip(embeds.as_chunks::<D>().0) {
                    x[i * D..(i + 1) * D].copy_from_slice(src);
                }
            }
        }
        let (distinct, times) = sequence.times(t[0], t[1], t[2]);
        let temb = time_embedding(g, v, &distinct)?;
        let ada = times
            .iter()
            .zip(&sequence.tags)
            .map(|(i, tag)| 3 * i + tag)
            .collect();
        let inv = &g.vectors[&format!("{prefix}.rope.inv_freq")];
        let rope = Rotary::new(sequence.tags.len(), 48, |i, j| {
            sequence.positions[i][j / 16] * inv[j % 16]
        });
        trace("h3.dit.input", None, &x)?;
        Ok(Self {
            x,
            rope,
            times,
            ada,
            temb,
            variant: v,
        })
    }

    pub fn block(&mut self, g: &Graph, i: usize) -> Result<(), String> {
        let p = format!("{}.blocks.{i}", self.variant.name());
        // Limit device residency to the current block. The largest output
        // (96,768 modulation coefficients) has at most four distinct rows.
        let key = format!("{p}.adaln_proj.linear");
        let table = g
            .run(&key, self.temb.len() / 2688)?
            .project(&key, &self.temb)?;
        let mut run = g.run_filtered(&format!("{p}."), self.times.len().min(256), |k| k != key)?;
        {
            let mut h = rms(&self.x, &g.vectors[&format!("{p}.norm1.weight")], EPS)?;
            modulate(&mut h, &table, &self.ada, 6, 0);
            let h = self_attention(&mut run, &p, &h, Some(&self.rope))?;
            gate(&mut self.x, &h, &table, &self.ada, 2);
        }
        let norm = &g.vectors[&format!("{p}.norm2.weight")];
        for (dst, ada) in self
            .x
            .chunks_mut(run.rows() * D)
            .zip(self.ada.chunks(run.rows()))
        {
            let mut h = rms(dst, norm, EPS)?;
            modulate(&mut h, &table, ada, 6, 3);
            let h = feed_forward(&mut run, &p, &h)?;
            gate(dst, &h, &table, ada, 5);
        }
        trace("h3.dit.block", Some(i), &self.x)?;
        Ok(())
    }

    fn velocities(self, g: &Graph, s: &Sequence) -> Result<(Vec<f32>, Vec<f32>), String> {
        let p = format!("{}.final_layer", self.variant.name());
        let mut run = g.run(&p, 256)?;
        let table = run.project(&format!("{p}.adaln_proj.linear"), &self.temb)?;
        // The two output heads are row-local. Only project rows the
        // schedulers actually consume, skipping text and frozen conditions.
        let start = s.tags.len() - s.target_audio - s.target_video;
        let mut h = rms(
            &self.x[start * D..],
            &g.vectors[&format!("{p}.norm.weight")],
            EPS,
        )?;
        modulate(&mut h, &table, &self.times[start..], 2, 0);
        let (audio, video) = h.split_at(s.target_audio * D);
        Ok((
            run.project(&format!("{p}.video_out"), video)?,
            run.project(&format!("{p}.audio_out"), audio)?,
        ))
    }
}

pub(super) fn denoise(
    g: &Graph,
    v: Variant,
    sequence: &mut Sequence,
    text: &[f32],
    video: &[f32],
    audio: &[f32],
    aug: f32,
) -> Result<(), String> {
    let refined = refine(g, v, text)?;
    for (i, (vs, as_)) in video.windows(2).zip(audio.windows(2)).enumerate() {
        let mut state = Step::new(g, v, sequence, &refined, [1. - vs[0], 1. - as_[0], aug])?;
        for layer in 0..50 {
            state.block(g, layer)?;
        }
        let (dv, da) = state.velocities(g, sequence)?;
        if dv.iter().chain(&da).any(|v| !v.is_finite()) {
            return Err(format!("nonfinite H3 velocity at step {i}"));
        }
        layout::step(&mut sequence.video, dv, vs[0], vs[1]);
        layout::step(&mut sequence.audio, da, as_[0], as_[1]);
        trace("h3.latents.video", Some(i), &sequence.video)?;
        trace("h3.latents.audio", Some(i), &sequence.audio)?;
    }
    Ok(())
}
