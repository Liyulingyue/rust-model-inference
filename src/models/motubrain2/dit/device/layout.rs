use super::{Config, Input, Matrix, Region, Weights, ACTION, TEXT, VIDEO};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Shape {
    pub rows: [usize; 3],
    pub features: usize,
    pub steps: usize,
}

impl Shape {
    pub fn new(cfg: &Config, input: &Input, text_rows: usize) -> Self {
        Self {
            rows: [
                input.observed.len(),
                input.action_valid.len() / cfg.action_dim,
                text_rows,
            ],
            features: input
                .features
                .first()
                .map_or(0, |x| x.len() / cfg.feature_dim),
            steps: input.steps,
        }
    }

    // Queries and residuals are contiguous in video, text, action order.
    pub fn start(self, stream: usize) -> usize {
        match stream {
            VIDEO => 0,
            TEXT => self.rows[VIDEO],
            ACTION => self.rows[VIDEO] + self.rows[TEXT],
            _ => unreachable!(),
        }
    }

    pub fn tokens(self) -> usize {
        self.rows.iter().sum()
    }
}

#[derive(Default)]
pub(super) struct Inventory {
    pub memory: Memory,
    pub count: usize,
    pub max_in: usize,
    pub max_out: usize,
    // Affine weights, biases and view embeddings are small enough to pack
    // together and upload once for the lifetime of the arena.
    pub constants: Vec<f32>,
    pub offsets: HashMap<usize, Region>,
}

#[derive(Default)]
pub(super) struct Memory {
    pub total: u64,
    pub peak_stage: u64,
}

impl Inventory {
    pub fn new(w: &Weights<'_>) -> Option<Self> {
        let mut inv = Self::default();
        inv.stage(w.input.linears())?;
        inv.add(&w.input.video_norm);
        inv.add(&w.input.action_norm);
        inv.add(&w.input.views);
        for block in &w.blocks {
            inv.stage(block.linears())?;
            for stream in &block.streams {
                inv.add(&stream.query_norm);
                inv.add(&stream.key_norm);
            }
            if let Some(f) = &block.feature {
                inv.add(&f.key_norm);
            }
        }
        inv.stage(w.heads.iter().flat_map(|h| [&h.scale, &h.output]))?;
        Some(inv)
    }

    fn add(&mut self, values: &[f32]) {
        if values.is_empty() {
            return;
        }
        self.offsets.insert(
            values.as_ptr() as usize,
            Region {
                offset: self.constants.len() * 4,
                size: values.len() * 4,
            },
        );
        self.constants.extend_from_slice(values);
    }

    fn stage<'a, 'w: 'a>(
        &mut self,
        matrices: impl IntoIterator<Item = &'a Matrix<'w>>,
    ) -> Option<()> {
        let mut bytes = 0;
        for m in matrices {
            self.count += 1;
            self.max_in = self.max_in.max(m.linear.n_in());
            self.max_out = self.max_out.max(m.linear.n_out());
            if let Some(bias) = m.linear.bias() {
                self.add(bias);
            }
            // Account for the shader's overread pad and allocation alignment.
            // Admission later charges the actual Vulkan memory requirement.
            bytes += (m.linear.weight_bytes()?.len() as u64 + 16).next_multiple_of(4096);
        }
        self.memory.total += bytes;
        self.memory.peak_stage = self.memory.peak_stage.max(bytes);
        Some(())
    }
}

impl Memory {
    /// Available memory is sampled *after* allocating the arena. When the
    /// whole bundle fits, the active stage is already included. Otherwise
    /// reserve one stage for streaming alongside the pinned subset.
    pub fn budget(&self, available: u64, limit: u64) -> u64 {
        let available = available - available / 20;
        if available.min(limit) >= self.total {
            available.min(limit)
        } else {
            available.saturating_sub(self.peak_stage).min(limit)
        }
    }
}

pub(super) struct Layout {
    pub shape: Shape,
    pub size: usize,
    pub tile: usize,
    pub cache_mod: bool,
    pub cache_features: bool,
    pub constants: Region,
    pub conditioning: Region,
    pub times: Region,
    pub text: Region,
    pub features: Region,
    pub views: Region,
    pub ropes: [Region; 2],
    pub state: Region,
    pub active: Region,
    pub step_input: Region,
    pub velocity: Region,
    pub tokens: Region,
    pub text_start: Region,
    pub time: Region,
    pub modulation: Region,
    pub scale: Region,
    pub q: Region,
    pub k: Region,
    pub v: Region,
    pub attended: Region,
    pub packed: Region,
    pub temp: Region,
    pub feature_kv: Region,
}

#[derive(Default)]
struct Arena(usize);

impl Arena {
    fn take(&mut self, words: usize) -> Option<Region> {
        let size = words.checked_mul(4)?;
        let offset = self.0;
        self.0 = offset.checked_add(size)?;
        Some(Region { offset, size })
    }
}

impl Layout {
    pub fn plan(cfg: &Config, shape: Shape, constants: usize, available: usize) -> Option<Self> {
        let largest = shape.rows.into_iter().max()?.max(shape.features);
        // A large device can use entire streams. Prefer reusing invariant
        // projections across steps over a larger scratch tile under pressure.
        for (cache_mod, cache_features) in [(true, true), (true, false), (false, false)] {
            let mut tile = largest;
            loop {
                if let Some(layout) = Self::new(
                    cfg,
                    shape,
                    constants,
                    tile,
                    cache_mod && shape.steps > 1,
                    cache_features && shape.steps > 1 && shape.features != 0,
                ) {
                    if layout.size <= available {
                        return Some(layout);
                    }
                }
                if tile <= 32 {
                    break;
                }
                tile = ((tile / 2) / 32).max(1) * 32;
            }
        }
        None
    }

    fn new(
        cfg: &Config,
        shape: Shape,
        constant_len: usize,
        tile: usize,
        cache_mod: bool,
        cache_features: bool,
    ) -> Option<Self> {
        let [video, action, text_rows] = shape.rows;
        let steps = shape.steps;
        let width = cfg.width;
        let head = cfg.head_width();
        let cells = shape.tokens() * width;
        let kv = cells + shape.features * width;
        let mut a = Arena::default();
        let constants = a.take(constant_len)?;
        // Conditioning, active masks and the initial state share one upload.
        // Only the final contiguous state is needed back on the host.
        let times = a.take(2 * steps * cfg.time_dim)?;
        let text = a.take(text_rows * cfg.text_dim)?;
        let features = a.take(shape.features * cfg.feature_dim * cfg.feature_layers.len())?;
        let views = a.take(if cfg.view_count > 0 { video } else { 0 })?;
        let ropes = [a.take(video * head * 3)?, a.take(action * head * 3)?];
        let active = a.take(video + action * cfg.action_dim)?;
        let state = a.take(video * cfg.video_dim + action * cfg.action_dim)?;
        let conditioning = Region {
            offset: times.offset,
            size: a.0 - times.offset,
        };
        let step_input = a.take(
            video * cfg.video_dim
                + action * cfg.action_dim * if cfg.mask_embedding { 2 } else { 1 },
        )?;
        let velocity = a.take(video * cfg.video_dim + action * cfg.action_dim)?;
        let tokens = a.take(cells)?;
        let text_start = a.take(text_rows * width)?;
        let time = a.take(2 * steps * width)?;
        let modulation = a.take(3 * 4 * width * if cache_mod { steps * cfg.depth } else { 1 })?;
        let scale = a.take(2 * steps * width)?;
        let q = a.take(cells)?;
        let k = a.take(kv)?;
        let v = a.take(kv)?;
        let attended = a.take(cells)?;
        // Scratch is shared by QKV, feature KV, the packed FFN and the
        // directional bridge's overlapping K/V compaction.
        let packed = a.take(
            (tile * (3 * width).max(2 * cfg.ffn_dim))
                .max(text_rows * width)
                .max(2 * steps * width),
        )?;
        let temp = a.take(tile * width.max(cfg.ffn_dim))?;
        let feature_kv = a.take(if cache_features {
            2 * cfg.feature_layers.len() * shape.features * width
        } else {
            0
        })?;
        Some(Self {
            shape,
            size: a.0,
            tile,
            cache_mod,
            cache_features,
            constants,
            conditioning,
            times,
            text,
            features,
            views,
            ropes,
            state,
            active,
            step_input,
            velocity,
            tokens,
            text_start,
            time,
            modulation,
            scale,
            q,
            k,
            v,
            attended,
            packed,
            temp,
            feature_kv,
        })
    }

    pub fn modulation(&self, layer: usize, stream: usize, step: usize, width: usize) -> Region {
        let (row, count) = if self.cache_mod {
            (
                (layer * 3 + stream) * self.shape.steps + step,
                self.shape.steps - step,
            )
        } else {
            (stream, 1)
        };
        span(self.modulation, row * 4 * width, count * 4 * width)
    }
}

pub(super) fn span(region: Region, first: usize, words: usize) -> Region {
    assert!(first <= region.size / 4 && words <= region.size / 4 - first);
    Region {
        offset: region.offset + first * 4,
        size: words * 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_plan_shrinks_scratch_then_drops_optional_tables() {
        let cfg = Config::parse(
            r#"{
            "video_dim":48,"action_dim":55,"text_dim":256,"width":256,"heads":2,
            "depth":3,"ffn_dim":512,"time_dim":256,"mask_embedding":true,
            "video_rope":[32,48,48],"action_rope":32,"rope_base":256.0,
            "action_frequency_scale":0.125,"bridge_start":1,"bridge_end":3,
            "directional":true,"view_count":3,"null_text_length":4,
            "feature_dim":256,"feature_layers":[1,2]
        }"#,
        )
        .unwrap();
        let shape = Shape {
            rows: [267, 24, 45],
            features: 132,
            steps: 30,
        };
        let sized = |tile, modulation, features| {
            Layout::new(&cfg, shape, 256, tile, modulation, features)
                .unwrap()
                .size
        };
        let plan = |size| Layout::plan(&cfg, shape, 256, size);
        let full = plan(usize::MAX).unwrap();
        assert_eq!(full.tile, 267);
        assert!(full.cache_mod && full.cache_features);
        let short = plan(sized(64, true, true)).unwrap();
        assert_eq!(short.tile, 64);
        assert!(short.cache_mod && short.cache_features);
        let reduced = plan(sized(32, true, false)).unwrap();
        assert!(reduced.cache_mod && !reduced.cache_features);
        let min = sized(32, false, false);
        let streamed = plan(min).unwrap();
        assert!(!streamed.cache_mod && !streamed.cache_features);
        assert!(plan(min - 1).is_none());
        // Last action modulation and the following text scale have disjoint
        // addresses, including the final partial projection tile.
        let last = full.modulation(2, ACTION, 29, cfg.width);
        assert_eq!(last.end(), full.modulation(2, TEXT, 0, cfg.width).offset);
        assert_eq!(last.size, 4 * cfg.width * 4);
    }

    #[test]
    fn cache_budget_reserves_only_the_streaming_overflow() {
        let gib = 1u64 << 30;
        let inv = Memory {
            total: 39 * gib,
            peak_stage: 2 * gib,
        };
        assert!(inv.budget(48 * gib, u64::MAX) >= inv.total);
        assert!(inv.budget(96 * gib, u64::MAX) > 64 * gib);
        assert_eq!(
            inv.budget(10 * gib, u64::MAX),
            10 * gib - 10 * gib / 20 - 2 * gib
        );
        assert_eq!(inv.budget(gib, u64::MAX), 0);
        assert_eq!(inv.budget(96 * gib, 0), 0);
        assert_eq!(inv.budget(96 * gib, 3 * gib), 3 * gib);
    }
}
