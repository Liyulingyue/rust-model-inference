use super::{device::OutputProjection, AttentionInput, Config, Control, Layer, Model};
use crate::core::scratchpad::{KvCache, KvFormat};
use crate::ops::kernel::{PreparedRows, Weight};
use crate::ops::{
    dot_f32, f16_slice_to_f32, f16_to_f32, f32_slice_to_f16, math::sigmoid_inplace,
    rms_norm_inplace, rms_unit_inplace, softmax_ggml_inplace, softmax_ggml_with_sink, sum_sq_f32,
};
use crate::GGMLType;

struct LayerState {
    kv: KvCache,
    slots: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    attention: Vec<f32>,
    ffn: Vec<f32>,
}

pub(crate) struct Session<'m, 'a> {
    model: &'m Model<'a>,
    states: Vec<LayerState>,
    position: usize,
    capacity: usize,
    prepared: PreparedRows,
    q8: Vec<u8>,
    scales: Vec<f32>,
    /// The DSpark taps: the visits whose *input* hidden state the draft
    /// reads, and where their rows are kept.
    dspark: Option<DsparkTaps>,
    /// The state needed to undo rejected rows of a DSpark verification batch.
    snapshots: Option<Rollback>,
    /// Whether every row's logits are collected, not just the last one.
    ///
    /// The speculative verification needs them all: the logits of row `i`
    /// say what the target would produce at the position of draft `i`.
    collect_all_logits: bool,
    /// The collected logits, one row each.
    logits_rows: Vec<Vec<f32>>,
}

/// Map the DSpark tap ids to the slots their visits run in.
///
/// llama.cpp numbers the visits the way the loop runs them: the prelude
/// layers, then every pass through the core layers, then the closing
/// layers (`llama_model_inkling2_loop::graph`).  The cache slot of a
/// visit is a different number -- the repeated core layers get their own
/// slots, the closing layers reuse the physical ones -- so the tap ids
/// have to be translated.
///
/// A tap id equal to the visit count is the model's final output, which no
/// visit produces: it is `None` here.
pub(crate) fn dspark_tap_slots(
    cfg: &Config,
    physical: usize,
    taps: &[usize],
) -> Vec<Option<usize>> {
    let core = cfg.end - cfg.start;
    let closing_start = cfg.start + cfg.passes * core;
    let n_visits = closing_start + (physical - cfg.end);
    let mut out = Vec::with_capacity(taps.len());
    for &tap in taps {
        if tap < cfg.start {
            // A prelude layer: the visit id is the layer.
            out.push(Some(tap));
        } else if tap < closing_start {
            // A core layer: the visit id counts the passes.
            let offset = tap - cfg.start;
            let pass = offset / core;
            let layer = cfg.start + offset % core;
            let slot = if pass == 0 {
                layer
            } else {
                // The repeated core layers get their own slots.
                physical + (pass - 1) * core + (layer - cfg.start)
            };
            out.push(Some(slot));
        } else if tap < n_visits {
            // A closing layer: the visit id counts them after the core.
            out.push(Some(cfg.end + (tap - closing_start)));
        } else {
            // The model's final output: no visit produces it.
            out.push(None);
        }
    }
    out
}

/// The DSpark target taps of one session.
///
/// The taps are the visits whose *input* hidden state the draft reads,
/// plus the model's final output: the draft's encoder fuses them into one
/// row per token, in the draft's order.
struct DsparkTaps {
    /// The taps in the draft's order: the visit's cache slot, or `None`
    /// for the model's final output.
    taps: Vec<Option<usize>>,
    /// The captured features, indexed by the token's position:
    /// `capacity * taps.len() * width`.
    ///
    /// The position is the index, not a running counter: a rejected draft
    /// rolls the session's position back, and the next round's row at the
    /// same position overwrites the rejected one.
    features: Vec<f32>,
    /// The width of one hidden state.
    width: usize,
    /// The rows captured so far.
    rows: usize,
}

/// The rollback state of one speculative verification.
///
/// The Inkling 2 loop keeps its state in two places: the KV ring buffer
/// (one row per position) and the short convolution histories (one per
/// visit).  A rejected draft left both behind, so the target has to put
/// them back the way they were before the rejected rows ran.
///
/// Upstream keeps the convolution state in the cache cells (llama.cpp's
/// recurrent state), so dropping the cells drops it too; here the two
/// live apart and the rollback has to handle both.
pub(crate) struct Rollback {
    /// The convolution state after every row of the verification batch.
    rows: Vec<Vec<f32>>,
    /// The KV slots saved before each draft row, in visit order.
    kv: Vec<Vec<KvSlot>>,
}

/// One visit's saved KV row.
struct KvSlot {
    /// The ring buffer slot.
    slot: usize,
    /// The saved keys.
    k: Vec<f32>,
    /// The saved values.
    v: Vec<f32>,
}

fn convolve(
    x: &mut [f32],
    history: &mut [f32],
    kernel: &[f32],
    taps: usize,
    dynamic: Option<(&[f32], usize)>,
) {
    let width = x.len();
    let scale = (1.0 + (if dynamic.is_some() { 2 } else { 1 } * taps) as f32)
        .sqrt()
        .recip();
    // The reference CPU path rounds groups of four products before summing.
    let whole_blocks = taps / 4 * 4;
    for (channel, value) in x.iter_mut().enumerate() {
        let weights = &kernel[channel * taps..(channel + 1) * taps];
        let past = &mut history[channel * (taps - 1)..(channel + 1) * (taps - 1)];
        let mut total = 0.0;
        for (index, (weight, sample)) in
            weights.iter().zip(past.iter().chain([&*value])).enumerate()
        {
            total = if index < whole_blocks {
                total + weight * sample
            } else {
                weight.mul_add(*sample, total)
            };
        }
        if let Some((weights, head_dim)) = dynamic {
            let offset = channel / head_dim * taps;
            total += weights[offset] * *value;
            for (lag, previous) in past.iter().rev().enumerate() {
                total += weights[offset + lag + 1] * previous;
            }
        }
        past.rotate_left(1);
        past[taps - 2] = *value;
        *value = (*value + total) * scale;
    }
    debug_assert_eq!(history.len(), width * (taps - 1));
}

fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32]) -> Vec<Vec<f32>> {
    let width = cur.len();
    let states: Vec<_> = blocks
        .iter()
        .rev()
        .map(Vec::as_slice)
        .chain([cur])
        .map(|x| {
            let mut x = x.to_vec();
            rms_unit_inplace(&mut x, 1e-6);
            x
        })
        .collect();
    let whole_blocks = states.len() / 4 * 4;
    queries
        .chunks_exact(width)
        .map(|q| {
            let factor = (width as f32).sqrt().recip();
            let mut scores: Vec<_> = states
                .iter()
                .map(|x| dot_f32(x, q, width) * factor)
                .collect();
            softmax_ggml_inplace(&mut scores);
            let mut out = vec![0.0; width];
            for (index, (row, score)) in states.iter().zip(scores).enumerate() {
                for (v, x) in out.iter_mut().zip(row) {
                    *v = if index < whole_blocks {
                        *v + score * x
                    } else {
                        score.mul_add(*x, *v)
                    };
                }
            }
            out
        })
        .collect()
}

fn clip(x: &mut [f32], scale: Option<&[f32]>, limit: f32, legacy: bool) {
    if let Some(scale) = scale {
        for (v, s) in x.iter_mut().zip(scale) {
            *v *= s;
        }
    }
    let norm = (sum_sq_f32(x) as f32).sqrt();
    if legacy {
        let inverse = norm.max(limit).recip();
        for value in x {
            *value = (*value * inverse) * limit;
        }
    } else {
        let gain = (limit / (norm + 1e-6)).min(1.0);
        for value in x {
            *value *= gain;
        }
    }
}

fn trace(name: &str, layer: Option<usize>, values: &[f32]) {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled(name) {
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            name,
            layer,
            &[values.len()],
            values,
        ));
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, layer, values);
}

impl<'m, 'a> Session<'m, 'a> {
    pub(crate) fn new(
        model: &'m Model<'a>,
        format: KvFormat,
        capacity: usize,
    ) -> Result<Self, String> {
        Self::with_taps(model, format, capacity, &[])
    }

    /// A session that also captures the DSpark target taps.
    ///
    /// `taps` holds the tapped visits in the draft's order.  A tap that
    /// names the model's last visit (`n_visits`) is the final output.
    pub(crate) fn with_taps(
        model: &'m Model<'a>,
        format: KvFormat,
        capacity: usize,
        taps: &[Option<usize>],
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        if capacity == 0 || capacity > cfg.context {
            return Err("Invalid Inkling 2 context capacity".into());
        }
        let mut states = Vec::new();
        let physical = model.layers.len();
        let core = cfg.end - cfg.start;
        for slot in 0..physical + (cfg.passes - 1) * core {
            let layer = &model.layers[if slot < physical {
                slot
            } else {
                cfg.start + (slot - physical) % core
            }];
            let kv_width = cfg.head_dim * layer.kv_heads;
            let slots = match layer.input {
                AttentionInput::Sliding(_) => capacity.min(cfg.window),
                AttentionInput::Full { .. } => capacity,
            };
            if slots
                .checked_mul(kv_width)
                .and_then(|n| n.checked_mul(4))
                .is_none_or(|size| size > isize::MAX as usize)
            {
                return Err("Inkling 2 KV capacity overflows".into());
            }
            let kv = match format {
                KvFormat::F32 => KvCache::new_f32(1, slots, kv_width),
                KvFormat::F16 => KvCache::new_f16(1, slots, kv_width),
            };
            let history = |width| vec![0.0; width * (cfg.taps - 1)];
            states.push(LayerState {
                kv,
                slots,
                k: history(kv_width),
                v: history(kv_width),
                attention: history(cfg.width),
                ffn: history(cfg.width),
            });
        }
        let max_in = model
            .layers
            .iter()
            .map(|l| l.o.n_in)
            .max()
            .unwrap_or(0)
            .max(cfg.inner)
            .max(cfg.width * 2);
        let dspark = if taps.is_empty() {
            None
        } else {
            Some(DsparkTaps {
                taps: taps.to_vec(),
                features: vec![0.0; capacity * taps.len() * cfg.width],
                width: cfg.width,
                rows: 0,
            })
        };
        Ok(Self {
            model,
            states,
            capacity,
            position: 0,
            prepared: PreparedRows::new(1, max_in),
            q8: vec![0; max_in],
            scales: vec![0.0; max_in.div_ceil(32)],
            dspark,
            snapshots: None,
            collect_all_logits: false,
            logits_rows: Vec::new(),
        })
    }

    /// Collect every row's logits, not just the last one.
    ///
    /// The rows are cleared when the next forward pass starts.
    pub(crate) fn set_collect_all_logits(&mut self, collect: bool) {
        self.collect_all_logits = collect;
    }

    /// The logits of one collected row.
    pub(crate) fn logits_row(&self, row: usize) -> Result<&[f32], String> {
        self.logits_rows
            .get(row)
            .map(|row| row.as_slice())
            .ok_or_else(|| format!("the Inkling 2 session has no logits for row {row}"))
    }

    /// The width of one captured row: the taps, concatenated.
    pub(crate) fn dspark_feature_width(&self) -> Option<usize> {
        let taps = self.dspark.as_ref()?;
        Some(taps.taps.len() * taps.width)
    }

    /// The captured target features, indexed by the token's position: the
    /// tapped visits and the model's final output, concatenated in the
    /// draft's order.
    pub(crate) fn dspark_features(&self) -> Option<&[f32]> {
        let taps = self.dspark.as_ref()?;
        Some(&taps.features)
    }

    /// Record one tap's hidden state.
    fn capture_tap(&mut self, visit: usize, values: &[f32]) {
        let position = self.position;
        let Some(taps) = self.dspark.as_mut() else {
            return;
        };
        let Some(slot) = taps.taps.iter().position(|&tap| tap == Some(visit)) else {
            return;
        };
        let width = taps.width;
        let at = (position * taps.taps.len() + slot) * width;
        taps.features[at..at + width].copy_from_slice(&values[..width]);
    }

    /// Record the model's final output.
    fn capture_final(&mut self, values: &[f32]) {
        let position = self.position;
        let Some(taps) = self.dspark.as_mut() else {
            return;
        };
        let Some(slot) = taps.taps.iter().position(|&tap| tap.is_none()) else {
            return;
        };
        let width = taps.width;
        let at = (position * taps.taps.len() + slot) * width;
        taps.features[at..at + width].copy_from_slice(&values[..width]);
    }

    /// The convolution state of every visit, in visit order.
    ///
    /// The short convolution histories are the only state the loop keeps
    /// outside the KV cache; a rejected draft has to put them back.
    fn conv_state(&self) -> Vec<f32> {
        let total: usize = self
            .states
            .iter()
            .map(|state| state.k.len() + state.v.len() + state.attention.len() + state.ffn.len())
            .sum();
        let mut out = Vec::with_capacity(total);
        for state in &self.states {
            out.extend_from_slice(&state.k);
            out.extend_from_slice(&state.v);
            out.extend_from_slice(&state.attention);
            out.extend_from_slice(&state.ffn);
        }
        out
    }

    /// Put the convolution state back.
    fn restore_conv_state(&mut self, saved: &[f32]) {
        let mut at = 0usize;
        for state in &mut self.states {
            for history in [
                &mut state.k,
                &mut state.v,
                &mut state.attention,
                &mut state.ffn,
            ] {
                let n = history.len();
                if at + n > saved.len() {
                    return;
                }
                history.copy_from_slice(&saved[at..at + n]);
                at += n;
            }
        }
    }

    /// Save the KV row of each visit before the draft overwrites it.
    fn save_kv_row(states: &[LayerState], position: usize) -> Vec<KvSlot> {
        states
            .iter()
            .map(|state| {
                let width = match &state.kv {
                    KvCache::F16(cache) => cache.k.len() / state.slots,
                    KvCache::F32(cache) => cache.k.len() / state.slots,
                };
                let slot = position % state.slots;
                let at = slot * width;
                let mut k = vec![0.0f32; width];
                let mut v = vec![0.0f32; width];
                match &state.kv {
                    KvCache::F16(cache) => {
                        f16_slice_to_f32(&cache.k[at..at + width], &mut k);
                        f16_slice_to_f32(&cache.v[at..at + width], &mut v);
                    }
                    KvCache::F32(cache) => {
                        k.copy_from_slice(&cache.k[at..at + width]);
                        v.copy_from_slice(&cache.v[at..at + width]);
                    }
                }
                KvSlot { slot, k, v }
            })
            .collect()
    }

    /// Put one visit's saved KV row back.
    fn restore_kv_row(&mut self, visit: usize, saved: &KvSlot) {
        let state = &mut self.states[visit];
        let width = saved.k.len();
        let at = saved.slot * width;
        match &mut state.kv {
            KvCache::F16(cache) => {
                f32_slice_to_f16(&saved.k, &mut cache.k[at..at + width]);
                f32_slice_to_f16(&saved.v, &mut cache.v[at..at + width]);
            }
            KvCache::F32(cache) => {
                cache.k[at..at + width].copy_from_slice(&saved.k);
                cache.v[at..at + width].copy_from_slice(&saved.v);
            }
        }
    }

    pub(crate) fn begin_snapshots(&mut self) {
        self.snapshots = Some(Rollback {
            rows: Vec::new(),
            kv: Vec::new(),
        });
    }

    pub(crate) fn take_rollback(&mut self) -> Rollback {
        self.snapshots
            .take()
            .expect("DSpark snapshots were started")
    }

    /// Put the state back to the row the target accepted.
    ///
    /// `accepted` is the number of accepted drafts, so the rows
    /// `0 ..= accepted` are committed and the rows after them are not.
    pub(crate) fn restore_rollback(
        &mut self,
        rollback: &Rollback,
        accepted: usize,
        positions: &[usize],
    ) {
        if let Some(state) = rollback.rows.get(accepted) {
            self.restore_conv_state(state);
        }
        // Undo overwrites in reverse order because draft rows can share a ring slot.
        for rows in rollback.kv.iter().skip(accepted).rev() {
            for (visit, saved) in rows.iter().enumerate() {
                self.restore_kv_row(visit, saved);
            }
        }
        if let Some(position) = positions.get(accepted) {
            self.position = position + 1;
        }
    }

    fn project(&mut self, weight: &Weight<'_>, x: &[f32]) -> Result<Vec<f32>, String> {
        self.project_with_output(weight, x, None)
    }

    fn project_with_output(
        &mut self,
        weight: &Weight<'_>,
        x: &[f32],
        projection: Option<&mut OutputProjection>,
    ) -> Result<Vec<f32>, String> {
        if let Some(projection) = projection {
            if let Some(logits) = projection.try_forward(weight, x)? {
                return Ok(logits);
            }
        }
        let mut out = vec![0.0; weight.n_out];
        if weight.ggml_type == GGMLType::IQ4_NL {
            // GGUF IQ4_NL uses 32-value activation blocks. Expert down
            // projections are 1152 wide, which cannot use Q8_K blocks.
            crate::ops::kernel::iq4_nl::matmul_q8_0(
                weight,
                x,
                &mut self.q8,
                &mut self.scales,
                &mut out,
                &self.model.pool,
            );
        } else {
            self.prepared.prepare(
                x,
                1,
                weight.n_in,
                weight.needs_q8_0_activation(),
                weight.uses_q8_k(),
            )?;
            self.prepared
                .matmul_ggml(weight, x, &mut out, &self.model.pool)?;
        }
        Ok(out)
    }

    fn control(&mut self, gate: &Control<'_>, x: &mut [f32], msg: &[f32]) -> Result<(), String> {
        let mut input = x.to_vec();
        rms_unit_inplace(&mut input, 1e-6);
        let hidden = input.len();
        input.extend_from_slice(msg);
        rms_unit_inplace(&mut input[hidden..], 1e-6);
        let low = self.project(&gate.down, &input)?;
        let gain = self.project(&gate.gain, &low)?;
        let forget = self.project(&gate.forget, &low)?;
        for (i, x) in x.iter_mut().enumerate() {
            *x = (*x - forget[i].tanh() * *x) + gain[i].tanh() * msg[i];
        }
        Ok(())
    }

    fn layer(
        &mut self,
        physical: usize,
        slot: usize,
        mut cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
    ) -> Result<Vec<f32>, String> {
        let model = self.model;
        let cfg = &model.cfg;
        let layer = &model.layers[physical];
        // The DSpark draft reads the *input* hidden state of its tapped
        // visits, exactly like llama.cpp's `t_layer_inp`.
        self.capture_tap(slot, &cur);
        let sliding = matches!(layer.input, AttentionInput::Sliding(_));
        let mut inputs = if physical == 0 {
            vec![cur.clone(); 3]
        } else {
            let mut x = mix(blocks, &cur, &layer.attn_query);
            if sliding {
                x.resize(3, x[0].clone());
            }
            x
        };
        if let Some(msg) = messages {
            let ctrls = &layer
                .repeat
                .as_ref()
                .expect("core layer has loop controls")
                .controls;
            for i in 0..3 {
                self.control(&ctrls[i], &mut inputs[i], &msg[i])?;
            }
        }
        let dynamic = match &layer.input {
            AttentionInput::Sliding(norm) => {
                for x in &mut inputs {
                    rms_norm_inplace(x, norm, cfg.eps);
                }
                None
            }
            AttentionInput::Full {
                norms,
                k_dynamic,
                v_dynamic,
            } => {
                for (x, norm) in inputs.iter_mut().zip(norms) {
                    rms_norm_inplace(x, norm, cfg.eps);
                }
                Some((
                    self.project(k_dynamic, &inputs[1])?,
                    self.project(v_dynamic, &inputs[2])?,
                ))
            }
        };
        let mut q = self.project(&layer.q, &inputs[0])?;
        let mut k = self.project(&layer.k, &inputs[1])?;
        let mut v = self.project(&layer.v, &inputs[2])?;
        let mut r = self.project(&layer.relative, &inputs[0])?;
        let sink = self.project(&layer.sink, &inputs[0])?;
        let state = &mut self.states[slot];
        convolve(
            &mut k,
            &mut state.k,
            &layer.k_conv,
            cfg.taps,
            dynamic.as_ref().map(|d| (d.0.as_slice(), cfg.head_dim)),
        );
        convolve(
            &mut v,
            &mut state.v,
            &layer.v_conv,
            cfg.taps,
            dynamic.as_ref().map(|d| (d.1.as_slice(), cfg.head_dim)),
        );
        let tau = if sliding {
            1.0
        } else {
            1.0 + cfg.log_alpha
                * (((self.position + 1) as f32 / cfg.log_floor as f32).max(1.0)).ln()
        };
        let legacy_clip = model.arch == super::LEGACY_ARCH;
        for (head, scale) in q
            .chunks_exact_mut(cfg.head_dim)
            .zip(layer.q_scale.chunks_exact(cfg.head_dim))
        {
            clip(head, Some(scale), cfg.qk_clip, legacy_clip);
            head.iter_mut().for_each(|x| *x *= tau);
        }
        for head in k.chunks_exact_mut(cfg.head_dim) {
            clip(head, None, cfg.qk_clip, legacy_clip);
        }
        for head in v.chunks_exact_mut(cfg.head_dim) {
            rms_unit_inplace(head, cfg.eps);
        }
        for (head, scale) in r
            .chunks_exact_mut(cfg.relative)
            .zip(layer.r_scale.chunks_exact(cfg.relative))
        {
            clip(head, Some(scale), cfg.rel_clip, legacy_clip);
            head.iter_mut().for_each(|x| *x *= tau);
        }
        trace("inkling2.q", Some(slot), &q);
        trace("inkling2.k", Some(slot), &k);
        trace("inkling2.v", Some(slot), &v);
        trace("inkling2.relative", Some(slot), &r);
        let mut attn = attention(cfg, layer, state, self.position, &q, &k, &v, &r, &sink);
        let mut gate = self.project(&layer.gate, &inputs[0])?;
        sigmoid_inplace(&mut gate);
        for (x, g) in attn.iter_mut().zip(gate) {
            *x *= g;
        }
        let mut attn = self.project(&layer.o, &attn)?;
        convolve(
            &mut attn,
            &mut self.states[slot].attention,
            &layer.attn_conv,
            cfg.taps,
            None,
        );
        trace("inkling2.attn_out", Some(slot), &attn);
        if physical.is_multiple_of(cfg.block) {
            blocks.push(cur);
            cur = attn;
        } else {
            for (x, a) in cur.iter_mut().zip(attn) {
                *x += a;
            }
        }
        let mut ff = mix(blocks, &cur, &layer.ffn_query).remove(0);
        if let Some(msg) = messages {
            self.control(
                &layer
                    .repeat
                    .as_ref()
                    .expect("core layer has loop controls")
                    .controls[3],
                &mut ff,
                &msg[3],
            )?;
        }
        rms_norm_inplace(&mut ff, &layer.ffn_norm, cfg.eps);
        let mut scores = self.project(&layer.router, &ff)?;
        sigmoid_inplace(&mut scores);
        let mut experts: Vec<_> = (0..cfg.experts)
            .map(|i| (i, scores[i] + layer.route_bias[i]))
            .collect();
        experts.sort_unstable_by(|(i, x), (j, y)| y.total_cmp(x).then_with(|| i.cmp(j)));
        let chosen = &experts[..cfg.routes];
        let total = chosen
            .iter()
            .map(|(i, _)| f64::from(scores[*i]))
            .sum::<f64>() as f32
            + 1e-20;
        let inv_beta = cfg.beta.recip();
        let inv_up_beta = cfg.up_beta.recip();
        let mut ffn = vec![0.0; cfg.width];
        for &(i, _) in chosen {
            let mut gate_up = self.project(&layer.gate_up[i], &ff)?;
            gate_up
                .iter_mut()
                .for_each(|value| *value *= layer.gate_up_scale[i]);
            let (gate, up) = gate_up.split_at_mut(cfg.inner);
            for (g, u) in gate.iter_mut().zip(up) {
                let sigmoid = 1.0 / (1.0 + (-*g).exp());
                *g = cfg.beta
                    * (*g * inv_beta).tanh()
                    * sigmoid
                    * (cfg.up_beta * (*u * inv_up_beta).tanh());
            }
            let down = self.project(&layer.down[i], gate)?;
            let weight = (scores[i] / total) * cfg.route_scale;
            for (out, v) in ffn.iter_mut().zip(down) {
                *out += (v * layer.down_scale[i]) * weight;
            }
        }
        convolve(
            &mut ffn,
            &mut self.states[slot].ffn,
            &layer.ffn_conv,
            cfg.taps,
            None,
        );
        trace("inkling2.ffn_out", Some(slot), &ffn);
        for (x, y) in cur.iter_mut().zip(ffn) {
            *x += y;
        }
        trace("inkling2.layer_out", Some(slot), &cur);
        Ok(cur)
    }

    pub(super) fn forward(
        &mut self,
        tokens: &[u32],
        projection: &mut OutputProjection,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty()
            || tokens.len() > self.capacity - self.position
            || tokens.iter().any(|&id| id as usize >= self.model.cfg.vocab)
        {
            return Err(
                "Empty Inkling 2 input, invalid token ID or context capacity exceeded".into(),
            );
        }
        let mut output = Vec::new();
        if self.collect_all_logits {
            self.logits_rows.clear();
        }
        for (index, &id) in tokens.iter().enumerate() {
            if index > 0 {
                if let Some(rollback) = self.snapshots.as_mut() {
                    rollback
                        .kv
                        .push(Self::save_kv_row(&self.states, self.position));
                }
            }
            let model = self.model;
            let cfg = &model.cfg;
            let mut cur = vec![0.0; cfg.width];
            model.embedding.embedding_lookup(id, &mut cur);
            rms_norm_inplace(&mut cur, &model.embedding_norm, cfg.eps);
            let mut blocks = Vec::new();
            for i in 0..cfg.start {
                cur = self.layer(i, i, cur, &mut blocks, None)?;
            }
            let prelude = cur.clone();
            let prefix = blocks.len();
            let mut bank = Vec::new();
            let mut previous = Vec::new();
            for pass in 0..cfg.passes {
                if pass > 0 {
                    bank = blocks.split_off(prefix + 1);
                    blocks.truncate(prefix);
                    previous = std::mem::replace(&mut cur, prelude.clone());
                }
                for i in cfg.start..cfg.end {
                    let (slot, msg) = if pass == 0 {
                        (i, None)
                    } else {
                        let ctrl = model.layers[i]
                            .repeat
                            .as_ref()
                            .expect("core layer has loop controls");
                        let slot =
                            model.layers.len() + (pass - 1) * (cfg.end - cfg.start) + i - cfg.start;
                        (slot, Some(mix(&bank, &previous, &ctrl.queries)))
                    };
                    cur = self.layer(i, slot, cur, &mut blocks, msg.as_deref())?;
                }
            }
            for i in cfg.end..model.layers.len() {
                cur = self.layer(i, i, cur, &mut blocks, None)?;
            }
            // The final output is the last DSpark tap, so the draft needs it
            // for every row; the logits only for the last one, unless the
            // speculative verification asks for all of them.
            let last = index + 1 == tokens.len();
            if last || self.dspark.is_some() || self.collect_all_logits {
                let mut x = mix(&blocks, &cur, &model.output_query).remove(0);
                rms_norm_inplace(&mut x, &model.output_norm, cfg.eps);
                if self.dspark.is_some() {
                    self.capture_final(&x);
                }
                if last || self.collect_all_logits {
                    trace("inkling2.result_norm", None, &x);
                    let mut logits =
                        self.project_with_output(&model.output, &x, Some(projection))?;
                    logits.truncate(cfg.vocab);
                    if cfg.softcap > 0.0 {
                        logits
                            .iter_mut()
                            .for_each(|x| *x = cfg.softcap * (*x / cfg.softcap).tanh());
                    }
                    if logits.iter().any(|x| !x.is_finite()) {
                        return Err("Inkling 2 produced non-finite logits".into());
                    }
                    trace("inkling2.logits", None, &logits);
                    if last {
                        output = logits;
                    } else {
                        self.logits_rows.push(logits);
                    }
                }
            }
            self.position += 1;
            if let Some(taps) = self.dspark.as_mut() {
                taps.rows += 1;
            }
            if self.snapshots.is_some() {
                let state = self.conv_state();
                self.snapshots
                    .as_mut()
                    .expect("the snapshot list exists")
                    .rows
                    .push(state);
            }
        }
        Ok(output)
    }
}

// The reference widens F16 KV values in chunks and sums the chunk dots in F64.
fn dot_widened_f16(a: &[f32], b: &[f32]) -> f32 {
    a.chunks(64)
        .zip(b.chunks(64))
        .map(|(a, b)| f64::from(dot_f32(a, b, a.len())))
        .sum::<f64>() as f32
}

#[allow(clippy::too_many_arguments)]
fn attention(
    cfg: &Config,
    layer: &Layer<'_>,
    state: &mut LayerState,
    position: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    relative: &[f32],
    sink: &[f32],
) -> Vec<f32> {
    let width = k.len();
    let offset = position % state.slots * width;
    match &mut state.kv {
        KvCache::F32(cache) => {
            cache.k[offset..offset + width].copy_from_slice(k);
            cache.v[offset..offset + width].copy_from_slice(v);
        }
        KvCache::F16(cache) => {
            f32_slice_to_f16(k, &mut cache.k[offset..offset + width]);
            f32_slice_to_f16(v, &mut cache.v[offset..offset + width]);
        }
    }
    let count = (position + 1).min(state.slots);
    let half_kv = matches!(state.kv, KvCache::F16(_));
    let first = position + 1 - count;
    // Keep live rows in their original reduction lanes after the window moves.
    let group = if half_kv { 64 } else { 16 };
    let prefix = first % group;
    let active = prefix..prefix + count;
    let padded = active.end.next_multiple_of(group);
    let offsets: Vec<_> = (first..=position)
        .map(|position| (position % state.slots) * width)
        .collect();
    let mut result = vec![0.0; q.len()];
    let mut scores = vec![f32::NEG_INFINITY; padded];
    let mut values = vec![0.0; padded];
    let mut scratch = vec![0.0; cfg.head_dim];
    let extent = layer.bias.len() / cfg.relative;
    let scale = (cfg.head_dim as f32).sqrt().recip();
    for (head, query) in q.chunks_exact(cfg.head_dim).enumerate() {
        let head_offset = head / (layer.heads / layer.kv_heads) * cfg.head_dim;
        let r = &relative[head * cfg.relative..(head + 1) * cfg.relative];
        let out = &mut result[head * cfg.head_dim..(head + 1) * cfg.head_dim];
        for (index, (score, &offset)) in scores[active.clone()].iter_mut().zip(&offsets).enumerate()
        {
            let start = offset + head_offset;
            let range = start..start + cfg.head_dim;
            let qk = match &state.kv {
                KvCache::F32(cache) => dot_f32(query, &cache.k[range], cfg.head_dim),
                KvCache::F16(cache) => {
                    f16_slice_to_f32(&cache.k[range], &mut scratch);
                    dot_widened_f16(query, &scratch)
                }
            };
            let lag = count - 1 - index;
            let bias = if lag < extent {
                dot_f32(
                    r,
                    &layer.bias[lag * cfg.relative..(lag + 1) * cfg.relative],
                    cfg.relative,
                )
            } else {
                0.0
            };
            *score = qk * scale + (bias - sink[head]);
        }
        scores[..active.start].fill(f32::NEG_INFINITY);
        scores[active.end..].fill(f32::NEG_INFINITY);
        softmax_ggml_with_sink(&mut scores, 0.0);
        for (dim, destination) in out.iter_mut().enumerate() {
            let column = head_offset + dim;
            *destination = match &state.kv {
                KvCache::F32(cache) => {
                    for (value, &offset) in values[active.clone()].iter_mut().zip(&offsets) {
                        *value = cache.v[offset + column];
                    }
                    dot_f32(&values, &scores, padded)
                }
                KvCache::F16(cache) => {
                    for (value, &offset) in values[active.clone()].iter_mut().zip(&offsets) {
                        *value = f16_to_f32(cache.v[offset + column]);
                    }
                    dot_widened_f16(&values, &scores)
                }
            };
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_convolution_uses_newest_first_but_fixed_taps_are_oldest_first() {
        let mut history = vec![2.0, 3.0];
        let mut x = [5.0];
        convolve(
            &mut x,
            &mut history,
            &[1.0, 2.0, 3.0],
            3,
            Some((&[4.0, 5.0, 6.0], 1)),
        );
        assert_eq!(history, [3.0, 5.0]);
        assert!((x[0] - 75.0 / 7.0f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn depth_mix_returns_normalized_values() {
        let x = mix(&[vec![3.0, 0.0]], &[0.0, 4.0], &[0.0, 0.0]);
        assert!((x[0][0] - 0.5 * 2.0f32.sqrt()).abs() < 1e-6);
        assert!((x[0][1] - x[0][0]).abs() < 1e-6);
    }

    #[test]
    fn rejected_drafts_restore_wrapped_kv_rows() {
        use crate::compute::ComputePolicy;
        use crate::core::thread_pool::ComputePool;
        use std::sync::Arc;

        let values = [1.0f32, 0.0, 0.0, 1.0, -1.0, 0.3, 0.5, -1.0];
        let weight = |rows| {
            Weight::from_f32_bytes(bytemuck::cast_slice(&values[..rows * 2]), 2, rows).unwrap()
        };
        let model = Model {
            arch: super::super::ARCH,
            cfg: Config {
                width: 2,
                vocab: 4,
                context: 8,
                head_dim: 2,
                relative: 1,
                extent: 2,
                window: 2,
                taps: 2,
                block: 1,
                routes: 1,
                experts: 1,
                inner: 2,
                start: 0,
                end: 1,
                passes: 1,
                eps: 1e-6,
                qk_clip: 4.0,
                rel_clip: 4.0,
                log_floor: 1,
                log_alpha: 0.0,
                beta: 4.0,
                up_beta: 25.0,
                route_scale: 1.0,
                softcap: 0.0,
            },
            layers: vec![Layer {
                heads: 1,
                kv_heads: 1,
                input: AttentionInput::Sliding(vec![1.0; 2]),
                q: weight(2),
                k: weight(2),
                v: weight(2),
                o: weight(2),
                gate: weight(2),
                relative: weight(1),
                bias: vec![0.1, -0.1],
                sink: weight(1),
                q_scale: vec![1.0; 2],
                r_scale: vec![1.0],
                k_conv: vec![0.1; 4],
                v_conv: vec![0.1; 4],
                attn_conv: vec![0.1; 4],
                ffn_conv: vec![0.1; 4],
                attn_query: vec![],
                ffn_query: vec![0.0; 2],
                ffn_norm: vec![1.0; 2],
                router: weight(1),
                route_bias: vec![0.0],
                gate_up: vec![weight(4)],
                down: vec![weight(2)],
                gate_up_scale: vec![1.0],
                down_scale: vec![1.0],
                repeat: None,
            }],
            embedding: weight(4),
            embedding_norm: vec![1.0; 2],
            output: weight(4),
            output_query: vec![0.0; 2],
            output_norm: vec![1.0; 2],
            pool: Arc::new(ComputePool::new(1)),
        };
        let mut projection = OutputProjection::new(ComputePolicy::Cpu, &model.output).unwrap();
        let batch = [3, 2, 0, 1];
        let positions = [3, 4, 5, 6];
        for (format, accepted) in [
            (KvFormat::F32, 0),
            (KvFormat::F32, 1),
            (KvFormat::F16, 0),
            (KvFormat::F16, 1),
        ] {
            let mut plain = Session::new(&model, format, 8).unwrap();
            let mut speculative = Session::new(&model, format, 8).unwrap();
            plain.forward(&[0, 1, 2], &mut projection).unwrap();
            speculative.forward(&[0, 1, 2], &mut projection).unwrap();
            plain.forward(&batch[..=accepted], &mut projection).unwrap();
            speculative.begin_snapshots();
            speculative.set_collect_all_logits(true);
            speculative.forward(&batch, &mut projection).unwrap();
            speculative.set_collect_all_logits(false);
            let rollback = speculative.take_rollback();
            speculative.restore_rollback(&rollback, accepted, &positions);

            let expected = plain.forward(&[3], &mut projection).unwrap();
            let actual = speculative.forward(&[3], &mut projection).unwrap();
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 1e-6),
                "{format:?} with {accepted} accepted drafts: {actual:?} vs {expected:?}"
            );
        }
    }
}

#[cfg(all(test, feature = "parity-trace"))]
#[test]
#[ignore = "requires the published GGUF and a pinned llama.cpp capture"]
fn real_weight_oracle() {
    use crate::core::loader::GGUFLoader;
    use crate::core::thread_pool::ComputePool;
    use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
    use std::{env, fs, sync::Arc, time::Instant};

    let env = |key| env::var(key).unwrap_or_else(|_| panic!("Set {key}"));
    let source = GGUFLoader::from_file(env("RMI_INKLING_MODEL")).unwrap();
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap();
    let prompt = fs::read_to_string(env("RMI_INKLING_PROMPT")).unwrap();
    let tokens = tokenizer.encode(
        &prompt,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    );
    if let (Ok(path), Ok(ids)) = (
        env::var("RMI_INKLING_TOKENIZER_PROBE"),
        env::var("RMI_INKLING_TOKENIZER_IDS"),
    ) {
        let text = fs::read_to_string(path).unwrap();
        let expected = fs::read_to_string(ids).unwrap();
        let expected = expected
            .split_whitespace()
            .skip(1)
            .map(|id| id.parse::<u32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            tokenizer.encode(
                &text,
                EncodeOptions {
                    add_special: false,
                    parse_special: true
                }
            ),
            expected
        );
    }
    let oracle = fs::read_to_string(env("RMI_INKLING_ORACLE_IDS")).unwrap();
    let mut oracle = oracle.lines();
    let parse_id = |s: &str| s.parse::<u32>().unwrap();
    assert_eq!(
        tokens,
        oracle
            .next()
            .unwrap()
            .split_whitespace()
            .skip(1)
            .map(parse_id)
            .collect::<Vec<_>>()
    );
    let expected: Vec<_> = oracle
        .map(|line| parse_id(line.split_whitespace().nth(2).unwrap()))
        .collect();
    assert!(!expected.is_empty());
    let threads = env("RMI_INKLING_THREADS").parse().unwrap();
    let pool = Arc::new(ComputePool::new(threads));
    let model = Model::load(&source, pool, tokenizer.vocab_size()).unwrap();
    let format = match env("RMI_INKLING_KV").as_str() {
        "f16" => KvFormat::F16,
        "f32" => KvFormat::F32,
        other => panic!("Unexpected KV format {other}"),
    };
    let policy = match std::env::var("RMI_INKLING_COMPUTE").as_deref() {
        Ok("auto") => crate::compute::ComputePolicy::Auto,
        Ok("vulkan") => crate::compute::ComputePolicy::Vulkan,
        _ => crate::compute::ComputePolicy::Cpu,
    };
    let _scope = policy.configure_cli().unwrap();
    let mut session = Session::new(&model, format, tokens.len() + expected.len()).unwrap();
    let mut projection = OutputProjection::new(policy, &model.output).unwrap();
    let mut input = tokens;
    for (step, id) in expected.into_iter().enumerate() {
        let start = Instant::now();
        let logits = session.forward(&input, &mut projection).unwrap();
        let actual = crate::ops::sampling::sample_greedy_or_temperature(&logits, 0.0).unwrap();
        println!("step {step} {actual} {:.6}", start.elapsed().as_secs_f64());
        input = vec![id];
    }
}
