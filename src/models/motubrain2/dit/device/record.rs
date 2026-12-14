//! A recording borrows an already bound stage. There are no Vulkan
//! allocations, host transfers, fence waits or nested submissions here.
use super::layout::{span, Layout};
use super::{
    AttentionSpec, Block, Config, Feature, Matrix, Region, Result, TokenCommands, Update, Weights,
    Workspace, ACTION, EPS, TEXT, VIDEO,
};

#[derive(Default)]
pub(super) struct Counts {
    pub linears: usize,
    pub attention: usize,
    pub submissions: usize,
}

pub(super) struct Recording<'a> {
    pub workspace: &'a Workspace,
    pub cmd: &'a TokenCommands<'static>,
    pub cfg: &'a Config,
    pub counts: &'a mut Counts,
    pub step: usize,
}

// Keep in sync with motubrain_pointwise.comp.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
enum Point {
    Copy,
    Bias,
    Time,
    Modulation,
    HeadScale,
    SwiGlu,
}

#[derive(Default)]
struct Rms {
    residual: bool,
    cameras: Option<(Region, Region)>,
    rope: Option<Region>,
    value: Option<Region>,
    stride: usize,
}

const NONE: u32 = u32::MAX;

impl Recording<'_> {
    fn constant(&self, values: &[f32]) -> Region {
        self.workspace.constants[&(values.as_ptr() as usize)]
    }

    fn word(&self, region: Region, count: usize) -> Result<u32> {
        self.workspace
            .graph
            .ops()
            .f32_word(region, count, "Motubrain activation")
    }

    fn point(
        &self,
        op: Point,
        src: Region,
        dst: Region,
        width: usize,
        rows: usize,
        bias: Option<Region>,
    ) -> Result<()> {
        let count = width * rows;
        if count == 0 || (op == Point::Copy && src.offset == dst.offset && !self.workspace.bf16) {
            return Ok(());
        }
        let push = [
            self.word(
                src,
                if op == Point::SwiGlu {
                    2 * count
                } else {
                    count
                },
            )?,
            self.word(dst, count)?,
            count as u32,
            width as u32,
            bias.map(|b| self.word(b, width))
                .transpose()?
                .unwrap_or(NONE),
            op as u32,
            self.workspace.bf16 as u32,
        ];
        self.workspace
            .graph
            .dispatch(self.cmd, self.workspace.point, &push, count.div_ceil(64))
    }

    fn copy(&self, src: Region, dst: Region, count: usize) -> Result<()> {
        self.point(Point::Copy, src, dst, count, 1, None)
    }

    fn rms(
        &self,
        src: Region,
        dst: Region,
        scale: Region,
        width: usize,
        rows: usize,
        options: Rms,
    ) -> Result<()> {
        let stride = options.stride.max(width);
        let end = (rows - 1) * stride + width * if options.value.is_some() { 2 } else { 1 };
        let (cameras, views) = match options.cameras {
            Some((ids, views)) => (
                self.word(ids, rows)?,
                self.word(views, width * self.cfg.view_count)?,
            ),
            None => (NONE, NONE),
        };
        let rope = options
            .rope
            .map(|r| self.word(r, (rows / self.cfg.heads) * width * 3))
            .transpose()?
            .unwrap_or(NONE);
        let value = options
            .value
            .map(|r| self.word(r, rows * width))
            .transpose()?
            .unwrap_or(NONE);
        let push = [
            self.word(src, end)?,
            self.word(scale, width)?,
            self.word(dst, rows * width)?,
            width as u32,
            rows as u32,
            EPS.to_bits(),
            stride as u32,
            self.workspace.bf16 as u32,
            options.residual as u32,
            cameras,
            views,
            rope,
            self.cfg.heads as u32,
            value,
            crate::ops::rope::neox::coefficients_use_fma() as u32,
        ];
        self.workspace
            .graph
            .dispatch(self.cmd, self.workspace.rms, &push, rows)
    }

    fn project(
        &mut self,
        matrix: &Matrix<'_>,
        src: Region,
        dst: Region,
        rows: usize,
        finish: Point,
    ) -> Result<()> {
        self.workspace
            .graph
            .project(self.cmd, matrix.binding().weight, src, dst, rows)?;
        self.counts.linears += 1;
        let width = matrix.linear.n_out();
        let bias = matrix.linear.bias().map(|b| self.constant(b));
        debug_assert_eq!(bias.is_some(), finish != Point::Copy);
        self.point(finish, dst, dst, width, rows, bias)
    }

    /// The first dispatch packs the already constrained initial state. Each
    /// subsequent one updates it and packs the input for the next step.
    pub fn euler(&self, initial: bool, deltas: Option<[f32; 2]>) -> Result<()> {
        let l = &self.workspace.layout;
        let video = l.shape.rows[VIDEO] * self.cfg.video_dim;
        let action = l.shape.rows[ACTION] * self.cfg.action_dim;
        let count = video + action;
        let [dv, da] = deltas.unwrap_or_default();
        let push = [
            self.word(l.state, count)?,
            self.word(l.active, l.shape.rows[VIDEO] + action)?,
            self.word(l.velocity, count)?,
            self.word(
                l.step_input,
                count + usize::from(self.cfg.mask_embedding) * action,
            )?,
            count as u32,
            video as u32,
            self.cfg.video_dim as u32,
            self.cfg.action_dim as u32,
            self.cfg.mask_embedding as u32,
            self.workspace.bf16 as u32,
            initial as u32,
            if deltas.is_none() {
                l.shape.steps as u32
            } else {
                0
            },
            dv.to_bits(),
            da.to_bits(),
        ];
        self.workspace
            .graph
            .dispatch(self.cmd, self.workspace.euler, &push, count.div_ceil(64))
    }

    pub fn inputs(&mut self, w: &Weights<'_>) -> Result<()> {
        let l = &self.workspace.layout;
        let cfg = self.cfg;
        let width = cfg.width;
        let [video, action, text] = l.shape.rows;
        let a = &w.input;
        if self.step == 0 {
            self.euler(true, None)?;
            self.project(
                &a.time_in,
                l.times,
                l.packed,
                2 * l.shape.steps,
                Point::Time,
            )?;
            self.project(
                &a.time_out,
                l.packed,
                l.time,
                2 * l.shape.steps,
                Point::Time,
            )?;
            if text > 0 {
                self.project(&a.text, l.text, l.text_start, text, Point::Bias)?;
            }
        }
        let video_input = video * cfg.video_dim;
        self.project(&a.video, l.step_input, l.tokens, video, Point::Bias)?;
        let cameras = (cfg.view_count != 0).then(|| (l.views, self.constant(&a.views)));
        self.rms(
            l.tokens,
            l.tokens,
            self.constant(&a.video_norm),
            width,
            video,
            Rms {
                cameras,
                ..Rms::default()
            },
        )?;
        let actions = span(l.tokens, l.shape.start(ACTION) * width, action * width);
        self.project(
            &a.action,
            l.step_input.shifted(video_input * 4),
            actions,
            action,
            Point::Bias,
        )?;
        self.rms(
            actions,
            actions,
            self.constant(&a.action_norm),
            width,
            action,
            Rms::default(),
        )?;
        self.copy(
            l.text_start,
            span(l.tokens, video * width, text * width),
            text * width,
        )
    }

    /// Split heads before Q/K/V. The payload of one row is
    /// [q0, k0, v0, q1, k1, v1, ...], or [k0, v0, ...] for geometry.
    fn split(
        &self,
        packed: Region,
        rows: usize,
        query: Option<(Region, Region)>,
        keys: (Region, Region),
        values: Region,
        rope: Option<Region>,
    ) -> Result<()> {
        let head = self.cfg.head_width();
        let vectors = rows * self.cfg.heads;
        let mut stride = 2 * head;
        let mut k = packed;
        if let Some((q, norm)) = query {
            stride += head;
            self.rms(
                packed,
                q,
                norm,
                head,
                vectors,
                Rms {
                    stride,
                    rope,
                    ..Rms::default()
                },
            )?;
            k = packed.shifted(4 * head);
        }
        self.rms(
            k,
            keys.0,
            keys.1,
            head,
            vectors,
            Rms {
                stride,
                rope,
                value: Some(values),
                ..Rms::default()
            },
        )
    }

    fn prepare(
        &mut self,
        block: &Block<'_>,
        layer: usize,
        stream: usize,
        key_start: usize,
    ) -> Result<()> {
        let l = &self.workspace.layout;
        let width = self.cfg.width;
        let n = l.shape.rows[stream];
        if n == 0 {
            return Ok(());
        }
        let s = &block.streams[stream];
        let modulation = l.modulation(layer, stream, self.step, width);
        if self.step == 0 || !l.cache_mod {
            let ntime = if l.cache_mod { l.shape.steps } else { 1 };
            let t = (usize::from(stream == ACTION) * l.shape.steps + self.step) * width;
            self.project(
                &s.modulation,
                span(l.time, t, ntime * width),
                modulation,
                ntime,
                Point::Modulation,
            )?;
        }
        let head = self.cfg.head_width();
        for (first, rows) in tiles(n, l) {
            let start = (l.shape.start(stream) + first) * width;
            let kv = (key_start + first) * width;
            let tokens = span(l.tokens, start, rows * width);
            self.rms(tokens, l.temp, modulation, width, rows, Rms::default())?;
            self.project(&s.qkv, l.temp, l.packed, rows, Point::Copy)?;
            let rope = l
                .ropes
                .get(stream)
                .map(|&r| span(r, first * head * 3, rows * head * 3));
            self.split(
                l.packed,
                rows,
                Some((span(l.q, start, rows * width), self.constant(&s.query_norm))),
                (span(l.k, kv, rows * width), self.constant(&s.key_norm)),
                span(l.v, kv, rows * width),
                rope,
            )?;
        }
        Ok(())
    }

    fn feature(&mut self, feature: &Feature<'_>) -> Result<()> {
        let l = &self.workspace.layout;
        let width = self.cfg.width;
        let dim = self.cfg.feature_dim;
        let n = l.shape.features;
        let count = n * width;
        let dst = l.shape.tokens() * width;
        let keys = span(l.k, dst, count);
        let values = span(l.v, dst, count);
        let (k, v) = if l.cache_features {
            let offset = 2 * feature.slot * count;
            (
                span(l.feature_kv, offset, count),
                span(l.feature_kv, offset + count, count),
            )
        } else {
            (keys, values)
        };
        if self.step == 0 || !l.cache_features {
            for (first, rows) in tiles(n, l) {
                let src = span(l.features, (feature.slot * n + first) * dim, rows * dim);
                self.project(&feature.input, src, l.temp, rows, Point::Copy)?;
                self.project(&feature.kv, l.temp, l.packed, rows, Point::Copy)?;
                self.split(
                    l.packed,
                    rows,
                    None,
                    (
                        span(k, first * width, rows * width),
                        self.constant(&feature.key_norm),
                    ),
                    span(v, first * width, rows * width),
                    None,
                )?;
            }
        }
        if l.cache_features {
            self.copy(k, keys, count)?;
            self.copy(v, values, count)?;
        }
        Ok(())
    }

    fn attention(
        &mut self,
        query_start: usize,
        queries: usize,
        key_start: usize,
        keys: usize,
    ) -> Result<()> {
        let l = &self.workspace.layout;
        let width = self.cfg.width;
        let head = self.cfg.head_width();
        let spec = AttentionSpec {
            query_tokens: queries,
            key_tokens: keys,
            query_heads: self.cfg.heads,
            key_value_heads: self.cfg.heads,
            head_dim: head,
            scale: 1.0 / (head as f32).sqrt(),
            causal: false,
        };
        let out = span(l.attended, query_start * width, queries * width);
        self.workspace.graph.ops().record_online_attention(
            self.cmd,
            span(l.q, query_start * width, queries * width),
            span(l.k, key_start * width, keys * width),
            span(l.v, key_start * width, keys * width),
            out,
            spec,
            0,
            0,
            width,
            false,
            false,
        )?;
        self.counts.attention += 1;
        self.copy(out, out, queries * width)
    }

    fn update(&mut self, update: &Update<'_>, layer: usize, stream: usize) -> Result<()> {
        let l = &self.workspace.layout;
        let width = self.cfg.width;
        let ffn = self.cfg.ffn_dim;
        let modulation = l.modulation(layer, stream, self.step, width);
        let factor = |chunk| span(modulation, chunk * width, width);
        for (first, rows) in tiles(l.shape.rows[stream], l) {
            let start = (l.shape.start(stream) + first) * width;
            let tokens = span(l.tokens, start, rows * width);
            let attended = span(l.attended, start, rows * width);
            self.project(&update.projection, attended, l.temp, rows, Point::Copy)?;
            self.rms(
                l.temp,
                tokens,
                factor(1),
                width,
                rows,
                Rms {
                    residual: true,
                    ..Rms::default()
                },
            )?;
            self.rms(tokens, l.temp, factor(2), width, rows, Rms::default())?;
            self.project(&update.up, l.temp, l.packed, rows, Point::Copy)?;
            self.point(Point::SwiGlu, l.packed, l.temp, ffn, rows, None)?;
            self.project(&update.down, l.temp, l.packed, rows, Point::Copy)?;
            self.rms(
                l.packed,
                tokens,
                factor(3),
                width,
                rows,
                Rms {
                    residual: true,
                    ..Rms::default()
                },
            )?;
        }
        Ok(())
    }

    pub fn block(&mut self, block: &Block<'_>, layer: usize) -> Result<()> {
        let l = &self.workspace.layout;
        let [video, action, text] = l.shape.rows;
        let bridge = (self.cfg.bridge_start..self.cfg.bridge_end).contains(&layer);
        // Bridge K/V: [video, action, text, features]. Outside the bridge,
        // [video, text, action, features] serves both disjoint attentions.
        self.prepare(block, layer, VIDEO, 0)?;
        self.prepare(
            block,
            layer,
            ACTION,
            if bridge { video } else { video + text },
        )?;
        self.prepare(
            block,
            layer,
            TEXT,
            if bridge { video + action } else { video },
        )?;
        let extra = if let Some(f) = &block.feature {
            self.feature(f)?;
            l.shape.features
        } else {
            0
        };
        let first = if bridge { 0 } else { video + text };
        self.attention(
            video + text,
            action,
            first,
            l.shape.tokens() - first + extra,
        )?;
        if bridge && self.cfg.directional && text != 0 {
            // Action sees the whole bridge. For the visual pass remove the
            // action span. The text source and destination can overlap.
            let width = self.cfg.width;
            let count = text * width;
            for buffer in [l.k, l.v] {
                self.copy(
                    span(buffer, (video + action) * width, count),
                    l.packed,
                    count,
                )?;
                self.copy(l.packed, span(buffer, video * width, count), count)?;
            }
        }
        let queries = if block.streams[TEXT].update.is_some() {
            video + text
        } else {
            video
        };
        let keys = if bridge && !self.cfg.directional {
            l.shape.tokens()
        } else {
            video + text
        };
        self.attention(0, queries, 0, keys)?;
        for (i, stream) in block.streams.iter().enumerate() {
            if let Some(update) = &stream.update {
                self.update(update, layer, i)?;
            }
        }
        Ok(())
    }

    pub fn heads(&mut self, w: &Weights<'_>) -> Result<()> {
        let l = &self.workspace.layout;
        let width = self.cfg.width;
        for (i, h) in w.heads.iter().enumerate() {
            let start = i * l.shape.steps * width;
            if self.step == 0 {
                self.project(
                    &h.scale,
                    span(l.time, start, l.shape.steps * width),
                    span(l.scale, start, l.shape.steps * width),
                    l.shape.steps,
                    Point::HeadScale,
                )?;
            }
            let scale = span(l.scale, start + self.step * width, width);
            let offset = if i == VIDEO {
                0
            } else {
                l.shape.rows[VIDEO] * self.cfg.video_dim
            };
            let dim = h.output.linear.n_out();
            for (first, rows) in tiles(l.shape.rows[i], l) {
                let src = span(l.tokens, (l.shape.start(i) + first) * width, rows * width);
                self.rms(src, l.temp, scale, width, rows, Rms::default())?;
                self.project(
                    &h.output,
                    l.temp,
                    span(l.velocity, offset + first * dim, rows * dim),
                    rows,
                    Point::Bias,
                )?;
            }
        }
        Ok(())
    }
}

fn tiles(n: usize, layout: &Layout) -> impl Iterator<Item = (usize, usize)> {
    let tile = layout.tile;
    (0..n)
        .step_by(tile)
        .map(move |first| (first, (n - first).min(tile)))
}
