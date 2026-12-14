use super::{
    trace, Decoder, FeedForward, Mlp, DENSE_WIDTH, EOS, EPS, EXPERTS, EXPERT_WIDTH, HEADS,
    HEAD_DIM, HIDDEN, ROPE_BASE, SHARED_WIDTH, VOCAB,
};
use crate::models::unlimited_ocr::decoder::NUM_EXPERTS_PER_TOK;
use crate::models::unlimited_svg::{MAX_CONTEXT, VISUAL_TOKENS};
use crate::ops::nn::AttentionSpec;
use crate::ops::nn::Linear;
use crate::vulkan::dense::{ResidentLinear, UploadedBuffers};
use crate::vulkan::ops::{
    fill_rope_neox, ArenaRegion, ExpertSelection, OperatorBindings, Qwen3Ops, RopeLayout,
    TokenCommands,
};
use crate::vulkan::{VulkanContext, VulkanError};

type Result<T> = std::result::Result<T, VulkanError>;

const PREFILL_ROWS: usize = 128;
const USED_EXPERTS: usize = NUM_EXPERTS_PER_TOK;
const CHECKPOINT_WIDTH: usize = HIDDEN + EXPERTS;

const ROUTE_SHADER: &[u8] = include_bytes!("../../../../shaders/bin/usvg_moe_route.spv");
const ARGMAX_SHADER: &[u8] = include_bytes!("../../../../shaders/bin/usvg_argmax.spv");

struct Layout {
    prompt: ArenaRegion,
    keys: ArenaRegion,
    values: ArenaRegion,
    rope: ArenaRegion,
    normed: ArenaRegion,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    attended: ArenaRegion,
    scores: ArenaRegion,
    branch: ArenaRegion,
    gate: ArenaRegion,
    up: ArenaRegion,
    router: ArenaRegion,
    routed: ArenaRegion,
    expert_ids: ArenaRegion,
    expert_weights: ArenaRegion,
    logits: ArenaRegion,
    selected: ArenaRegion,
    checkpoints: ArenaRegion,
    bytes: usize,
}

impl Layout {
    fn new(capacity: usize, prompt_rows: usize, layers: usize) -> Result<Self> {
        if capacity > MAX_CONTEXT || prompt_rows == 0 || prompt_rows > capacity {
            return Err(VulkanError::UnsupportedShape(
                "invalid Unlimited-SVG decoder capacity".into(),
            ));
        }
        let mut bytes = 0usize;
        let mut region = |rows: usize, width: usize| -> Result<ArenaRegion> {
            let size = rows
                .checked_mul(width)
                .and_then(|size| size.checked_mul(4))
                .ok_or(VulkanError::OutOfMemory)?;
            let region = ArenaRegion {
                offset: bytes,
                size,
            };
            bytes = bytes.checked_add(size).ok_or(VulkanError::OutOfMemory)?;
            Ok(region)
        };
        let rows = prompt_rows.min(PREFILL_ROWS);
        let kv_rows = layers
            .checked_mul(capacity)
            .ok_or(VulkanError::OutOfMemory)?;
        let ff_width = DENSE_WIDTH
            .max(USED_EXPERTS * EXPERT_WIDTH)
            .max(SHARED_WIDTH);
        Ok(Self {
            prompt: region(prompt_rows, HIDDEN)?,
            keys: region(kv_rows, HIDDEN)?,
            values: region(kv_rows, HIDDEN)?,
            rope: region(capacity, HEAD_DIM)?,
            normed: region(rows, HIDDEN)?,
            q: region(rows, HIDDEN)?,
            k: region(rows, HIDDEN)?,
            v: region(rows, HIDDEN)?,
            attended: region(rows, HIDDEN)?,
            scores: region(capacity, HEADS)?,
            branch: region(rows, HIDDEN)?,
            gate: region(rows, ff_width)?,
            up: region(rows, ff_width)?,
            router: region(rows, EXPERTS)?,
            routed: region(rows, USED_EXPERTS * HIDDEN)?,
            expert_ids: region(rows, USED_EXPERTS)?,
            expert_weights: region(rows, USED_EXPERTS)?,
            logits: region(1, VOCAB)?,
            selected: region(1, 1)?,
            checkpoints: region(layers, CHECKPOINT_WIDTH)?,
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_route_shader_carries_the_same_topology_as_the_host() {
        // The shader routes the experts on its own, with its own copies of
        // the topology. If the host and the shader disagree, one side
        // splits the logits into 64 experts while the other selects 6 --
        // so the shader's constants are pinned to the shared ones here.
        let source = include_str!("../../../../shaders/glsl/usvg_moe_route.comp");
        assert!(
            source.contains(&format!("const uint EXPERTS = {EXPERTS}u;")),
            "the route shader's expert count drifted from the host's {EXPERTS}"
        );
        assert!(
            source.contains(&format!("const uint USED = {USED_EXPERTS}u;")),
            "the route shader's used count drifted from the host's {USED_EXPERTS}"
        );
    }

    #[test]
    fn max_context_layout_fits_a_four_gib_storage_buffer() {
        let layout =
            Layout::new(MAX_CONTEXT, crate::models::unlimited_svg::PROMPT_TOKENS, 12).unwrap();
        assert_eq!(layout.keys.size, 12 * MAX_CONTEXT * HIDDEN * 4);
        assert_eq!(layout.values.size, layout.keys.size);
        assert!(layout.bytes <= u32::MAX as usize);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn device_router_and_greedy_selection_match_cpu() -> Result<()> {
        let context = crate::ops::shared_vulkan_context().map_err(VulkanError::InitFailed)?;
        let mut ops = Qwen3Ops::new_with_size(context, 4096, 1)?;
        let route = ops.add_shader(ROUTE_SHADER)?;
        let argmax = ops.add_shader(ARGMAX_SHADER)?;
        let logits = ArenaRegion {
            offset: 0,
            size: EXPERTS * 2 * 4,
        };
        let ids = ArenaRegion {
            offset: logits.end(),
            size: USED_EXPERTS * 2 * 4,
        };
        let weights = ArenaRegion {
            offset: ids.end(),
            size: USED_EXPERTS * 2 * 4,
        };
        let token = ArenaRegion {
            offset: weights.end(),
            size: 4,
        };

        let mut scores = [0.0; EXPERTS * 2];
        for (id, score) in [(7, 3.0), (43, 1.0), (9, 6.0), (3, 2.0), (14, 6.0), (2, 2.0)] {
            scores[EXPERTS + id] = score;
        }
        ops.write_f32(logits, &scores)?;
        let commands = TokenCommands::begin(context)?;
        ops.record_custom(
            &commands,
            route,
            None,
            &[word(logits), word(ids), word(weights)],
            [1, 1, 2],
        )?;
        ops.record_custom(
            &commands,
            argmax,
            None,
            &[word(logits), scores.len() as u32, word(token)],
            [1, 1, 1],
        )?;
        commands.submit_and_wait()?;

        let ids = ops.read_f32(ids, USED_EXPERTS * 2)?;
        let weights = ops.read_f32(weights, USED_EXPERTS * 2)?;
        for (row, scores) in scores.chunks_exact_mut(EXPERTS).enumerate() {
            crate::ops::softmax_inplace(scores);
            let mut expected: Vec<_> = (0..EXPERTS).collect();
            expected.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            expected[..USED_EXPERTS].sort_unstable();
            for (slot, id) in expected.into_iter().take(USED_EXPERTS).enumerate() {
                let offset = row * USED_EXPERTS + slot;
                assert_eq!(ids[offset].to_bits(), id as u32);
                assert!((weights[offset] - scores[id]).abs() <= 1e-6);
            }
        }
        assert_eq!(ops.read_f32(token, 1)?[0], (EXPERTS + 9) as f32);

        ops.write_f32(logits, &[f32::NAN])?;
        let commands = TokenCommands::begin(context)?;
        ops.record_custom(
            &commands,
            argmax,
            None,
            &[word(logits), scores.len() as u32, word(token)],
            [1, 1, 1],
        )?;
        commands.submit_and_wait()?;
        assert_eq!(ops.read_f32(token, 1)?[0], -1.0);
        Ok(())
    }
}

fn slice(region: ArenaRegion, start: usize, len: usize) -> ArenaRegion {
    let relative = start * 4;
    let size = len * 4;
    assert!(relative + size <= region.size);
    ArenaRegion {
        offset: region.offset + relative,
        size,
    }
}

/// Upload one host-side projection to the device. The shared Vulkan layer
/// takes the weight and the mode rather than the model-facing `Linear`,
/// so the dependency runs from the model towards the shared layer.
fn resident(
    ops: &mut Qwen3Ops<'static>,
    buffers: &mut UploadedBuffers,
    linear: &Linear<'_>,
) -> Result<ResidentLinear> {
    let binding = linear.binding();
    ResidentLinear::upload(ops, buffers, binding.weight, binding.mode)
}

fn word(region: ArenaRegion) -> u32 {
    (region.offset / 4) as u32
}

struct DeviceMlp {
    gate: ResidentLinear,
    up: ResidentLinear,
    down: ResidentLinear,
    width: usize,
}

impl DeviceMlp {
    fn upload(
        ops: &mut Qwen3Ops<'static>,
        buffers: &mut UploadedBuffers,
        mlp: &Mlp<'_>,
    ) -> Result<Self> {
        let [gate, up, down] = mlp.projections();
        Ok(Self {
            gate: resident(ops, buffers, gate)?,
            up: resident(ops, buffers, up)?,
            down: resident(ops, buffers, down)?,
            width: gate.n_out(),
        })
    }

    fn upload_experts(
        ops: &mut Qwen3Ops<'static>,
        buffers: &mut UploadedBuffers,
        experts: &[Mlp<'_>],
    ) -> Result<Self> {
        let [gate, up, down] = std::array::from_fn(|projection| {
            experts
                .iter()
                .map(|mlp| {
                    let binding = mlp.projections()[projection].binding();
                    (binding.weight, binding.mode)
                })
                .collect::<Vec<_>>()
        });
        Ok(Self {
            gate: ResidentLinear::upload_experts(ops, buffers, &gate)?,
            up: ResidentLinear::upload_experts(ops, buffers, &up)?,
            down: ResidentLinear::upload_experts(ops, buffers, &down)?,
            width: EXPERT_WIDTH,
        })
    }
}

struct Routed {
    router: ResidentLinear,
    experts: DeviceMlp,
    shared: DeviceMlp,
}

enum DeviceFeedForward {
    Dense(DeviceMlp),
    Routed(Box<Routed>),
}

struct DeviceLayer {
    q: ResidentLinear,
    k: ResidentLinear,
    v: ResidentLinear,
    o: ResidentLinear,
    input_norm: OperatorBindings,
    post_norm: OperatorBindings,
    ff: DeviceFeedForward,
}

fn bind_norm(
    ops: &mut Qwen3Ops<'static>,
    buffers: &mut UploadedBuffers,
    norm: &[f32],
) -> Result<OperatorBindings> {
    ops.bind_buffers(&[buffers.upload_f32(norm)?])
}

#[derive(Clone, Copy)]
struct Checkpoints {
    router: bool,
    layers: bool,
    logits: bool,
}

impl Checkpoints {
    fn selected() -> Self {
        #[cfg(feature = "parity-trace")]
        let enabled = crate::parity_trace::enabled;
        #[cfg(not(feature = "parity-trace"))]
        let enabled = |_| false;
        Self {
            router: enabled("usvg.router"),
            layers: enabled("usvg.decoder_layer"),
            logits: enabled("usvg.logits"),
        }
    }
}

pub(in crate::models::unlimited_svg) struct DeviceDecoder {
    ops: Qwen3Ops<'static>,
    _buffers: UploadedBuffers,
    layout: Layout,
    layers: Vec<DeviceLayer>,
    norm: OperatorBindings,
    head: ResidentLinear,
    no_qk_norm: OperatorBindings,
    route: usize,
    argmax: usize,
    capacity: usize,
}

impl DeviceDecoder {
    pub(in crate::models::unlimited_svg) fn new(
        decoder: &Decoder<'_>,
        context: &'static VulkanContext,
        capacity: usize,
        max_rows: usize,
    ) -> Result<Self> {
        let layout = Layout::new(capacity, max_rows, decoder.layers.len())?;
        // Arena, RoPE, final norm and head have one set apiece. A routed layer needs thirteen.
        let descriptor_sets = 4 + 13 * decoder.layers.len();
        let mut ops = Qwen3Ops::new_device_local_with_size(context, layout.bytes, descriptor_sets)?;
        let route = ops.add_shader(ROUTE_SHADER)?;
        let argmax = ops.add_shader(ARGMAX_SHADER)?;
        let no_qk_norm = ops.bind_buffers(&[])?;
        let mut buffers = UploadedBuffers::new(context);
        let mut layers = Vec::with_capacity(decoder.layers.len());
        for layer in &decoder.layers {
            let ff = match &layer.ff {
                FeedForward::Dense(mlp) => {
                    DeviceFeedForward::Dense(DeviceMlp::upload(&mut ops, &mut buffers, mlp)?)
                }
                FeedForward::Routed {
                    gate,
                    experts,
                    shared,
                } => DeviceFeedForward::Routed(Box::new(Routed {
                    router: resident(&mut ops, &mut buffers, gate)?,
                    experts: DeviceMlp::upload_experts(&mut ops, &mut buffers, experts)?,
                    shared: DeviceMlp::upload(&mut ops, &mut buffers, shared)?,
                })),
            };
            layers.push(DeviceLayer {
                q: resident(&mut ops, &mut buffers, &layer.q)?,
                k: resident(&mut ops, &mut buffers, &layer.k)?,
                v: resident(&mut ops, &mut buffers, &layer.v)?,
                o: resident(&mut ops, &mut buffers, &layer.o)?,
                input_norm: bind_norm(&mut ops, &mut buffers, &layer.input_norm)?,
                post_norm: bind_norm(&mut ops, &mut buffers, &layer.post_norm)?,
                ff,
            });
        }
        let norm = bind_norm(&mut ops, &mut buffers, &decoder.norm)?;
        let head = resident(&mut ops, &mut buffers, &decoder.head)?;
        let mut coefficients = vec![0.0; capacity * HEAD_DIM];
        for (position, row) in coefficients.chunks_exact_mut(HEAD_DIM).enumerate() {
            fill_rope_neox(row, position, ROPE_BASE);
        }
        ops.write_f32(layout.rope, &coefficients)?;
        Ok(Self {
            ops,
            _buffers: buffers,
            layout,
            layers,
            norm,
            head,
            no_qk_norm,
            route,
            argmax,
            capacity,
        })
    }

    pub(in crate::models::unlimited_svg) fn generate(
        &self,
        decoder: &Decoder<'_>,
        hidden: &[f32],
        (vision, visual): (&Qwen3Ops<'static>, ArenaRegion),
        max_tokens: usize,
    ) -> Result<Vec<u32>> {
        let visual_end = (VISUAL_TOKENS + 1) * HIDDEN;
        let rows = hidden.len() / HIDDEN;
        let layout = &self.layout;
        if hidden.len() < visual_end
            || hidden.len() % HIDDEN != 0
            || hidden.len() > layout.prompt.size / 4
            || visual.size != VISUAL_TOKENS * HIDDEN * 4
            || max_tokens == 0
            || rows
                .checked_add(max_tokens - 1)
                .is_none_or(|end| end > self.capacity)
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid Unlimited-SVG device prompt".into(),
            ));
        }
        // The image rows are already on the device. Upload only the text embeddings.
        self.ops.write_f32(layout.prompt, &hidden[..HIDDEN])?;
        self.ops
            .write_f32(layout.prompt.shifted(visual_end * 4), &hidden[visual_end..])?;
        let mut commands = TokenCommands::begin(self.ops.context())?;
        self.ops
            .record_copy_from(&commands, vision, visual, layout.prompt.shifted(HIDDEN * 4))?;
        let trace = Checkpoints::selected();
        for position in (0..rows).step_by(PREFILL_ROWS) {
            let chunk_rows = (rows - position).min(PREFILL_ROWS);
            let chunk = slice(layout.prompt, position * HIDDEN, chunk_rows * HIDDEN);
            let last = position + chunk_rows == rows;
            commands =
                self.record_layers(commands, chunk, position, chunk_rows, last.then_some(trace))?;
            if !last {
                commands = commands.flush()?;
            }
        }
        let last = slice(layout.prompt, (rows - 1) * HIDDEN, HIDDEN);
        let mut token = self.finish(commands, last, trace)?;
        let mut output = Vec::new();
        let mut embedding = [0.0; HIDDEN];
        let token_input = slice(layout.prompt, 0, HIDDEN);
        for step in 0..max_tokens {
            if token == EOS {
                break;
            }
            output.push(token);
            if step + 1 < max_tokens {
                decoder
                    .embedding
                    .embedding_lookup(token, &mut embedding)
                    .map_err(VulkanError::UnsupportedShape)?;
                self.ops.write_f32(token_input, &embedding)?;
                let commands = TokenCommands::begin(self.ops.context())?;
                let commands =
                    self.record_layers(commands, token_input, rows + step, 1, Some(trace))?;
                token = self.finish(commands, token_input, trace)?;
            }
        }
        Ok(output)
    }

    fn record_layers(
        &self,
        mut commands: TokenCommands<'static>,
        hidden: ArenaRegion,
        position: usize,
        rows: usize,
        trace: Option<Checkpoints>,
    ) -> Result<TokenCommands<'static>> {
        let ops = &self.ops;
        let l = &self.layout;
        let coefficients = slice(l.rope, position * HEAD_DIM, rows * HEAD_DIM);
        let layers_per_submit = if rows > 1 { 1 } else { 3 };
        for (index, layer) in self.layers.iter().enumerate() {
            if index > 0 && index % layers_per_submit == 0 {
                // Bound in-flight work on long prefill and dispatches per decode submission.
                commands = commands.flush()?;
            }
            ops.record_rms_norm_rows(
                &commands,
                layer.input_norm,
                hidden,
                l.normed,
                HIDDEN,
                EPS,
                rows,
                HIDDEN,
                HIDDEN,
            )?;
            for (projection, output) in [(&layer.q, l.q), (&layer.k, l.k), (&layer.v, l.v)] {
                projection.record(ops, &commands, l.normed, HIDDEN, output, HIDDEN, rows, None)?;
            }
            ops.record_qk_norm_rope_layout_rows(
                &commands,
                self.no_qk_norm,
                l.q,
                l.k,
                HEADS,
                HEADS,
                HEAD_DIM,
                coefficients,
                EPS,
                false,
                false,
                rows,
                RopeLayout::Neox,
            )?;
            self.record_attention(&commands, index, position, rows)?;
            layer.o.record(
                ops, &commands, l.attended, HIDDEN, l.branch, HIDDEN, rows, None,
            )?;
            ops.record_add_rows(&commands, hidden, l.branch, HIDDEN, rows)?;
            ops.record_rms_norm_rows(
                &commands,
                layer.post_norm,
                hidden,
                l.normed,
                HIDDEN,
                EPS,
                rows,
                HIDDEN,
                HIDDEN,
            )?;
            let checkpoint = l.checkpoints.shifted(index * CHECKPOINT_WIDTH * 4);
            match &layer.ff {
                DeviceFeedForward::Dense(mlp) => {
                    self.record_mlp(&commands, mlp, rows)?;
                    ops.record_add_rows(&commands, hidden, l.branch, HIDDEN, rows)?;
                }
                DeviceFeedForward::Routed(moe) => {
                    moe.router.record(
                        ops, &commands, l.normed, HIDDEN, l.router, EXPERTS, rows, None,
                    )?;
                    if trace.is_some_and(|trace| trace.router) {
                        let last = slice(l.router, (rows - 1) * EXPERTS, EXPERTS);
                        ops.record_copy_from(&commands, ops, last, checkpoint)?;
                    }
                    ops.record_custom(
                        &commands,
                        self.route,
                        None,
                        &[word(l.router), word(l.expert_ids), word(l.expert_weights)],
                        [1, 1, rows as u32],
                    )?;
                    self.record_experts(&commands, &moe.experts, rows)?;
                    self.record_mlp(&commands, &moe.shared, rows)?;
                    ops.record_nemotron_moe_reduce(
                        &commands,
                        hidden,
                        l.routed,
                        l.expert_weights,
                        l.branch,
                        HIDDEN,
                        USED_EXPERTS,
                        rows,
                        true,
                    )?;
                }
            }
            if trace.is_some_and(|trace| trace.layers) {
                let last = slice(hidden, (rows - 1) * HIDDEN, HIDDEN);
                ops.record_copy_from(&commands, ops, last, checkpoint.shifted(EXPERTS * 4))?;
            }
        }
        Ok(commands)
    }

    fn record_attention(
        &self,
        commands: &TokenCommands<'_>,
        layer: usize,
        position: usize,
        rows: usize,
    ) -> Result<()> {
        let ops = &self.ops;
        let l = &self.layout;
        let cache_len = self.capacity * HIDDEN;
        let keys = slice(l.keys, layer * cache_len, cache_len);
        let values = slice(l.values, layer * cache_len, cache_len);
        for (input, cache) in [(l.k, keys), (l.v, values)] {
            ops.record_copy_from(
                commands,
                ops,
                slice(input, 0, rows * HIDDEN),
                cache.shifted(position * HIDDEN * 4),
            )?;
        }
        if rows == 1 {
            ops.record_attention_scores_f32_rows(
                commands,
                l.q,
                keys,
                l.scores,
                0,
                1,
                position,
                self.capacity,
                HEADS,
                HEADS,
                HEAD_DIM,
                rows,
            )?;
            ops.record_softmax_f32_rows(commands, l.scores, HEADS, position, rows, false)?;
            ops.record_attention_values_f32_kv_rows(
                commands,
                l.scores,
                values,
                l.attended,
                0,
                1,
                position,
                self.capacity,
                HEADS,
                HEADS,
                HEAD_DIM,
                rows,
                false,
            )
        } else {
            ops.record_online_attention(
                commands,
                l.q,
                keys,
                values,
                l.attended,
                AttentionSpec {
                    query_tokens: rows,
                    key_tokens: position + rows,
                    query_heads: HEADS,
                    key_value_heads: HEADS,
                    head_dim: HEAD_DIM,
                    scale: (HEAD_DIM as f32).sqrt().recip(),
                    causal: true,
                },
                0,
                0,
                HEADS * HEAD_DIM,
                false,
                false,
            )
        }
    }

    fn record_mlp(&self, commands: &TokenCommands<'_>, mlp: &DeviceMlp, rows: usize) -> Result<()> {
        let l = &self.layout;
        let ops = &self.ops;
        mlp.gate.record(
            ops, commands, l.normed, HIDDEN, l.gate, mlp.width, rows, None,
        )?;
        mlp.up
            .record(ops, commands, l.normed, HIDDEN, l.up, mlp.width, rows, None)?;
        ops.record_silu_mul_rows_into(commands, l.gate, l.up, l.up, mlp.width, rows, true)?;
        mlp.down
            .record(ops, commands, l.up, mlp.width, l.branch, HIDDEN, rows, None)
    }

    fn record_experts(
        &self,
        commands: &TokenCommands<'_>,
        mlp: &DeviceMlp,
        rows: usize,
    ) -> Result<()> {
        let l = &self.layout;
        let ops = &self.ops;
        let selection = |slot| {
            Some(ExpertSelection {
                ids: l.expert_ids,
                count: EXPERTS,
                used: USED_EXPERTS,
                slot,
            })
        };
        let stride = USED_EXPERTS * mlp.width;
        for slot in 0..USED_EXPERTS {
            let offset = slot * mlp.width * 4;
            mlp.gate.record(
                ops,
                commands,
                l.normed,
                HIDDEN,
                l.gate.shifted(offset),
                stride,
                rows,
                selection(slot),
            )?;
            mlp.up.record(
                ops,
                commands,
                l.normed,
                HIDDEN,
                l.up.shifted(offset),
                stride,
                rows,
                selection(slot),
            )?;
        }
        ops.record_silu_mul_rows_into(commands, l.gate, l.up, l.up, stride, rows, true)?;
        for slot in 0..USED_EXPERTS {
            mlp.down.record(
                ops,
                commands,
                l.up.shifted(slot * mlp.width * 4),
                stride,
                l.routed.shifted(slot * HIDDEN * 4),
                USED_EXPERTS * HIDDEN,
                rows,
                selection(slot),
            )?;
        }
        Ok(())
    }

    fn finish(
        &self,
        commands: TokenCommands<'_>,
        hidden: ArenaRegion,
        checks: Checkpoints,
    ) -> Result<u32> {
        let ops = &self.ops;
        let l = &self.layout;
        ops.record_rms_norm_rows(
            &commands, self.norm, hidden, l.normed, HIDDEN, EPS, 1, HIDDEN, HIDDEN,
        )?;
        self.head
            .record(ops, &commands, l.normed, HIDDEN, l.logits, VOCAB, 1, None)?;
        ops.record_custom(
            &commands,
            self.argmax,
            None,
            &[word(l.logits), VOCAB as u32, word(l.selected)],
            [1, 1, 1],
        )?;
        commands.submit_and_wait()?;
        let mut token = [0.0];
        ops.read_f32_into(l.selected, &mut token)?;
        if !(0.0..VOCAB as f32).contains(&token[0]) || token[0].fract() != 0.0 {
            return Err(VulkanError::UnsupportedShape(
                "Non-finite Unlimited-SVG logits".into(),
            ));
        }
        if checks.router || checks.layers {
            let mut records = vec![0.0; self.layers.len() * CHECKPOINT_WIDTH];
            ops.read_f32_into(l.checkpoints, &mut records)?;
            for (index, (record, layer)) in records
                .chunks_exact(CHECKPOINT_WIDTH)
                .zip(&self.layers)
                .enumerate()
            {
                let (router, hidden) = record.split_at(EXPERTS);
                if checks.router && matches!(layer.ff, DeviceFeedForward::Routed(_)) {
                    trace("usvg.router", Some(index), &[EXPERTS], router);
                }
                if checks.layers {
                    trace("usvg.decoder_layer", Some(index), &[HIDDEN], hidden);
                }
            }
        }
        if checks.logits {
            let mut logits = vec![0.0; VOCAB];
            ops.read_f32_into(l.logits, &mut logits)?;
            trace("usvg.logits", None, &[VOCAB], &logits);
        }
        Ok(token[0] as u32)
    }
}
