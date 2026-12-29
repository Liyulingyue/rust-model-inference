use super::config::Config;
use super::execution::{Execution, Projections};
use super::request::Input;
use super::weights::{Block, Feature, Head, Matrix, Stream, Update, Weights};
use super::{trace, Precision};
use crate::ops::nn::AttentionSpec;
use crate::ops::rope::neox::rope_neox_apply_coefficients;
use crate::ops::{
    rms_norm_inplace, rms_unit_inplace, silu_inplace, silu_mul_inplace, vec_add_into,
};

#[cfg(feature = "vulkan")]
pub(super) mod device;

const EPS: f32 = 1e-6;
const VIDEO: usize = 0;
const ACTION: usize = 1;
const TEXT: usize = 2;

pub(super) struct Dit<'a> {
    pub cfg: &'a Config,
    pub precision: Precision,
    video_rope: Rope,
    action_rope: Rope,
}

impl<'a> Dit<'a> {
    pub fn new(cfg: &'a Config, precision: Precision, input: &Input) -> Self {
        let action_positions = (0..input.action_valid.len() / cfg.action_dim)
            .map(|row| [row as f32 * cfg.action_frequency_scale]);
        Self {
            cfg,
            precision,
            video_rope: Rope::new(
                input.positions.iter().map(|p| p.map(|n| n as f32)),
                cfg.video_rope,
                cfg.rope_base,
            ),
            action_rope: Rope::new(action_positions, [cfg.action_rope], cfg.rope_base),
        }
    }

    fn linear<'w>(
        &self,
        ex: &mut Projections<'_, 'w>,
        matrix: &Matrix<'w>,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        ex.run(matrix, x, self.precision)
    }

    fn affine_rms(&self, x: &mut [f32], weight: &[f32]) {
        for row in x.chunks_exact_mut(weight.len()) {
            rms_norm_inplace(row, weight, EPS);
        }
        self.precision.round(x);
    }

    fn scaled_rms(&self, x: &mut [f32], scale: &[f32], offset: f32) {
        let adjusted: Vec<_> = scale
            .iter()
            .map(|&x| self.precision.value(x + offset))
            .collect();
        for row in x.chunks_exact_mut(self.cfg.width) {
            rms_unit_inplace(row, EPS);
            for (cell, &factor) in row.iter_mut().zip(&adjusted) {
                *cell *= factor;
            }
        }
        self.precision.round(x);
    }

    fn action_input(&self, input: &Input, action: &[f32]) -> Vec<f32> {
        let cfg = self.cfg;
        let mut a = Vec::with_capacity(action.len() * if cfg.mask_embedding { 2 } else { 1 });
        for (row, valid) in action
            .chunks_exact(cfg.action_dim)
            .zip(input.action_valid.chunks_exact(cfg.action_dim))
        {
            a.extend(
                row.iter()
                    .zip(valid)
                    .map(|(&x, &ok)| if ok { x } else { 0.0 }),
            );
            if cfg.mask_embedding {
                a.extend(valid.iter().map(|&ok| f32::from(ok)));
            }
        }
        self.precision.round(&mut a);
        a
    }

    fn time_features(&self, times: [f32; 2]) -> Vec<f32> {
        let half = self.cfg.time_dim / 2;
        let mut features = Vec::with_capacity(2 * self.cfg.time_dim);
        for time in times {
            let t = self.precision.value(self.precision.value(time) * 1000.0);
            let phases: Vec<_> = (0..half)
                .map(|i| (-10000.0_f32.ln() * i as f32 / half as f32).exp() * t)
                .collect();
            features.extend(phases.iter().map(|x| x.cos()));
            features.extend(phases.iter().map(|x| x.sin()));
        }
        self.precision.round(&mut features);
        features
    }

    pub fn forward(
        &self,
        ex: &mut Execution,
        w: &Weights<'_>,
        input: &Input,
        video: &[f32],
        action: &[f32],
        time: [f32; 2],
    ) -> Result<[Vec<f32>; 2], String> {
        let cfg = self.cfg;
        let mut proj = ex.projections(w.input.linears())?;
        let mut v = video.to_vec();
        self.precision.round(&mut v);
        let mut v = self.linear(&mut proj, &w.input.video, &v)?;
        self.affine_rms(&mut v, &w.input.video_norm);
        for (row, &camera) in v.chunks_exact_mut(cfg.width).zip(&input.views) {
            vec_add_into(
                &w.input.views[camera * cfg.width..(camera + 1) * cfg.width],
                row,
            );
        }
        self.precision.round(&mut v);

        let a = self.action_input(input, action);
        let mut a = self.linear(&mut proj, &w.input.action, &a)?;
        self.affine_rms(&mut a, &w.input.action_norm);

        let mut text = if input.null_text {
            w.input.null_text.clone()
        } else {
            input.text.clone()
        };
        self.precision.round(&mut text);
        let text = self.linear(&mut proj, &w.input.text, &text)?;
        let time = self.time(&mut proj, w, time)?;
        ex.device_linears += proj.device_calls;
        drop(proj);

        let mut tokens = [v, a, text];
        for (layer, block) in w.blocks.iter().enumerate() {
            self.block(ex, block, &mut tokens, &time, &input.features, layer)?;
            for (name, rows) in [
                "motubrain2.block.video",
                "motubrain2.block.action",
                "motubrain2.block.text",
            ]
            .into_iter()
            .zip(&tokens)
            {
                trace(name, Some(layer), cfg.width, rows);
            }
        }

        let mut proj = ex.projections(w.heads.iter().flat_map(|h| [&h.scale, &h.output]))?;
        let video = self.head(
            &mut proj,
            &w.heads[VIDEO],
            &mut tokens[VIDEO],
            &time[..cfg.width],
        )?;
        let action = self.head(
            &mut proj,
            &w.heads[ACTION],
            &mut tokens[ACTION],
            &time[cfg.width..],
        )?;
        ex.device_linears += proj.device_calls;
        Ok([video, action])
    }

    fn time<'w>(
        &self,
        ex: &mut Projections<'_, 'w>,
        w: &Weights<'w>,
        times: [f32; 2],
    ) -> Result<Vec<f32>, String> {
        let features = self.time_features(times);
        let mut hidden = self.linear(ex, &w.input.time_in, &features)?;
        silu_inplace(&mut hidden);
        self.precision.round(&mut hidden);
        let mut embedding = self.linear(ex, &w.input.time_out, &hidden)?;
        // Block modulation and the output-scale head both start with the same SiLU.
        silu_inplace(&mut embedding);
        self.precision.round(&mut embedding);
        Ok(embedding)
    }

    fn prepare<'w>(
        &self,
        ex: &mut Projections<'_, 'w>,
        stream: &Stream<'w>,
        tokens: &[f32],
        time: &[f32],
        rope: Option<&Rope>,
    ) -> Result<(Qkv, Vec<f32>), String> {
        if tokens.is_empty() {
            return Ok((Qkv::default(), Vec::new()));
        }
        let modulation = self.linear(ex, &stream.modulation, time)?;
        let mut x = tokens.to_vec();
        self.scaled_rms(&mut x, &modulation[..self.cfg.width], 1.0);
        let mut qkv = Qkv::split(&self.linear(ex, &stream.qkv, &x)?, self.cfg.head_width());
        self.qk(&mut qkv.q, &stream.query_norm, rope);
        self.qk(&mut qkv.kv.k, &stream.key_norm, rope);
        Ok((qkv, modulation))
    }

    fn qk(&self, x: &mut [f32], norm: &[f32], rope: Option<&Rope>) {
        let head_width = self.cfg.head_width();
        for head in x.chunks_exact_mut(head_width) {
            rms_norm_inplace(head, norm, EPS);
        }
        if let Some(rope) = rope {
            rope.apply(x, self.cfg.width, head_width);
        }
        self.precision.round(x);
    }

    fn kv<'w>(
        &self,
        ex: &mut Projections<'_, 'w>,
        feature: &Feature<'w>,
        x: &[f32],
    ) -> Result<Kv, String> {
        let mut x = x.to_vec();
        self.precision.round(&mut x);
        let hidden = self.linear(ex, &feature.input, &x)?;
        let packed = self.linear(ex, &feature.kv, &hidden)?;
        let head = self.cfg.head_width();
        let mut out = Kv::with_capacity(packed.len() / 2);
        for pair in packed.chunks_exact(2 * head) {
            out.k.extend_from_slice(&pair[..head]);
            out.v.extend_from_slice(&pair[head..]);
        }
        self.affine_rms(&mut out.k, &feature.key_norm);
        Ok(out)
    }

    fn attend(&self, ex: &mut Execution, q: &[f32], kv: &Kv) -> Result<Vec<f32>, String> {
        let cfg = self.cfg;
        let mut result = ex.attend(
            q,
            &kv.k,
            &kv.v,
            AttentionSpec {
                query_tokens: q.len() / cfg.width,
                key_tokens: kv.k.len() / cfg.width,
                query_heads: cfg.heads,
                key_value_heads: cfg.heads,
                head_dim: cfg.head_width(),
                scale: 1.0 / (cfg.head_width() as f32).sqrt(),
                causal: false,
            },
        )?;
        self.precision.round(&mut result);
        Ok(result)
    }

    fn block(
        &self,
        ex: &mut Execution,
        block: &Block<'_>,
        tokens: &mut [Vec<f32>; 3],
        time: &[f32],
        features: &[Vec<f32>],
        index: usize,
    ) -> Result<(), String> {
        let width = self.cfg.width;
        let bridge = (self.cfg.bridge_start..self.cfg.bridge_end).contains(&index);
        let mut proj = ex.projections(block.linears())?;
        let (mut video, mv) = self.prepare(
            &mut proj,
            &block.streams[VIDEO],
            &tokens[VIDEO],
            &time[..width],
            Some(&self.video_rope),
        )?;
        let (action, ma) = self.prepare(
            &mut proj,
            &block.streams[ACTION],
            &tokens[ACTION],
            &time[width..],
            Some(&self.action_rope),
        )?;
        let (text, mt) = self.prepare(
            &mut proj,
            &block.streams[TEXT],
            &tokens[TEXT],
            &time[..width],
            None,
        )?;
        let feature_kv = block
            .feature
            .as_ref()
            .map(|f| self.kv(&mut proj, f, &features[f.slot]))
            .transpose()?;

        let mut visual_kv =
            Kv::with_capacity(video.kv.k.len() + action.kv.k.len() + text.kv.k.len());
        visual_kv.extend(&video.kv);
        if bridge && !self.cfg.directional {
            visual_kv.extend(&action.kv);
        }
        visual_kv.extend(&text.kv);
        let action_output = if bridge || feature_kv.is_some() {
            let mut action_kv = Kv::with_capacity(
                visual_kv.k.len()
                    + action.kv.k.len()
                    + feature_kv.as_ref().map_or(0, |kv| kv.k.len()),
            );
            if bridge {
                action_kv.extend(&video.kv);
            }
            action_kv.extend(&action.kv);
            if bridge {
                action_kv.extend(&text.kv);
            }
            if let Some(kv) = feature_kv {
                action_kv.extend(&kv);
            }
            self.attend(ex, &action.q, &action_kv)?
        } else {
            self.attend(ex, &action.q, &action.kv)?
        };
        drop(action);
        drop(video.kv);
        // The last block reads the text K/V but does not emit updated text.
        drop(text.kv);
        let video_cells = video.q.len();
        if block.streams[TEXT].update.is_some() {
            video.q.extend(text.q);
        }
        let visual = self.attend(ex, &video.q, &visual_kv)?;
        let (video_output, text_output) = visual.split_at(video_cells);
        let attended = [video_output, &action_output, text_output];
        for (i, modulation) in [mv, ma, mt].iter().enumerate() {
            if let Some(update) = &block.streams[i].update {
                if !tokens[i].is_empty() {
                    self.update(&mut proj, update, &mut tokens[i], attended[i], modulation)?;
                }
            }
        }
        ex.device_linears += proj.device_calls;
        Ok(())
    }

    fn update<'w>(
        &self,
        ex: &mut Projections<'_, 'w>,
        update: &Update<'w>,
        tokens: &mut [f32],
        attended: &[f32],
        modulation: &[f32],
    ) -> Result<(), String> {
        let width = self.cfg.width;
        let mut projected = self.linear(ex, &update.projection, attended)?;
        let gate = |chunk: usize| {
            modulation[chunk * width..(chunk + 1) * width]
                .iter()
                .map(|x| self.precision.value(x.tanh()))
                .collect::<Vec<_>>()
        };
        self.scaled_rms(&mut projected, &gate(1), 0.0);
        vec_add_into(&projected, tokens);
        self.precision.round(tokens);
        let mut hidden = tokens.to_vec();
        self.scaled_rms(&mut hidden, &modulation[2 * width..3 * width], 1.0);
        let up = self.linear(ex, &update.up, &hidden)?;
        let ffn = self.cfg.ffn_dim;
        let mut activated = Vec::with_capacity(up.len() / 2);
        for row in up.chunks_exact(2 * ffn) {
            let start = activated.len();
            activated.extend_from_slice(&row[ffn..]);
            silu_mul_inplace(&row[..ffn], &mut activated[start..]);
        }
        self.precision.round(&mut activated);
        let mut down = self.linear(ex, &update.down, &activated)?;
        self.scaled_rms(&mut down, &gate(3), 0.0);
        vec_add_into(&down, tokens);
        self.precision.round(tokens);
        Ok(())
    }

    fn head<'w>(
        &self,
        ex: &mut Projections<'_, 'w>,
        head: &Head<'w>,
        tokens: &mut [f32],
        time: &[f32],
    ) -> Result<Vec<f32>, String> {
        let scale = self.linear(ex, &head.scale, time)?;
        self.scaled_rms(tokens, &scale, 1.0);
        self.linear(ex, &head.output, tokens)
    }
}

#[derive(Default)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Kv {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            k: Vec::with_capacity(capacity),
            v: Vec::with_capacity(capacity),
        }
    }

    fn extend(&mut self, other: &Self) {
        self.k.extend_from_slice(&other.k);
        self.v.extend_from_slice(&other.v);
    }
}

#[derive(Default)]
struct Qkv {
    q: Vec<f32>,
    kv: Kv,
}

impl Qkv {
    fn split(packed: &[f32], head: usize) -> Self {
        // PyTorch unflattens as [token, head, 3, head_width].
        let mut q = Vec::with_capacity(packed.len() / 3);
        let mut kv = Kv::with_capacity(packed.len() / 3);
        for chunk in packed.chunks_exact(3 * head) {
            q.extend_from_slice(&chunk[..head]);
            kv.k.extend_from_slice(&chunk[head..2 * head]);
            kv.v.extend_from_slice(&chunk[2 * head..]);
        }
        Self { q, kv }
    }
}

struct Rope {
    axes: Vec<Axis>,
}

struct Axis {
    offset: usize,
    width: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    fn new<const N: usize>(
        positions: impl Iterator<Item = [f32; N]>,
        widths: [usize; N],
        base: f32,
    ) -> Self {
        let mut offset = 0;
        let mut axes = Vec::new();
        let mut freqs = Vec::new();
        for (axis, width) in widths.into_iter().enumerate().filter(|(_, w)| *w != 0) {
            axes.push(Axis {
                offset,
                width,
                cos: Vec::new(),
                sin: Vec::new(),
            });
            freqs.push((
                axis,
                (0..width / 2)
                    .map(|i| (-2.0 * i as f32 / width as f32 * base.ln()).exp())
                    .collect::<Vec<_>>(),
            ));
            offset += width;
        }
        for position in positions {
            for (axis, (index, freqs)) in axes.iter_mut().zip(&freqs) {
                for frequency in freqs {
                    let (sin, cos) = (position[*index] * frequency).sin_cos();
                    axis.sin.push(sin);
                    axis.cos.push(cos);
                }
            }
        }
        Self { axes }
    }

    fn apply(&self, x: &mut [f32], width: usize, head_width: usize) {
        for (i, row) in x.chunks_exact_mut(width).enumerate() {
            for axis in &self.axes {
                let half = axis.width / 2;
                let range = i * half..(i + 1) * half;
                for head in row.chunks_exact_mut(head_width) {
                    rope_neox_apply_coefficients(
                        &mut head[axis.offset..axis.offset + axis.width],
                        axis.width,
                        &axis.cos[range.clone()],
                        &axis.sin[range.clone()],
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_heads_before_splitting_qkv() {
        let qkv = Qkv::split(&[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.], 2);
        assert_eq!(qkv.q, [1., 2., 7., 8.]);
        assert_eq!(qkv.kv.k, [3., 4., 9., 10.]);
        assert_eq!(qkv.kv.v, [5., 6., 11., 12.]);
    }

    #[test]
    fn rotary_axes_do_not_mix_and_tail_is_unchanged() {
        let rope = Rope::new([[0., 1., 0.]].into_iter(), [2, 2, 2], 256.);
        let mut x = [1., 2., 1., 0., 3., 4., 5., 6.];
        rope.apply(&mut x, 8, 8);
        assert_eq!(&x[..2], &[1., 2.]);
        assert!((x[2] - 1.0f32.cos()).abs() < 1e-7);
        assert!((x[3] - 1.0f32.sin()).abs() < 1e-7);
        assert_eq!(&x[4..], &[3., 4., 5., 6.]);
    }
}
