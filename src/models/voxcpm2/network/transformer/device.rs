//! Resident MiniCPM stacks. Each stack call has one upload/submit/readback
//! boundary. A request owns the arena exclusively, with fresh cache lengths.
use super::super::{Network, PREFILL_ROWS};
use super::{Block, Rope, Stack, StackShape};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::ops::nn::{AttentionSpec, Linear};
use crate::ops::vec_add_into;
use crate::vulkan::dense::{ResidentLinear, UploadedBuffers};
use crate::vulkan::ops::{
    require_online_attention, ArenaRegion, ExternalKv, OperatorBindings, Qwen3Ops, RopeLayout,
    TokenCommands,
};
use crate::vulkan::{VulkanContext, VulkanError};
use std::sync::MutexGuard;

type Result<T> = std::result::Result<T, VulkanError>;

pub(crate) enum Cache {
    Cold,
    Ready(Box<Graph>),
    Unsupported,
}

pub(crate) struct Run<'s, 'a> {
    cache: MutexGuard<'s, Cache>,
    heads: Vec<&'s Linear<'a>>,
    stacks: [&'s Stack<'a>; 4],
    policy: ComputePolicy,
    positions: [usize; 2],
}

impl<'s, 'a> Run<'s, 'a> {
    pub(crate) fn acquire(
        network: &'s Network<'a>,
        policy: ComputePolicy,
    ) -> std::result::Result<Option<Self>, String> {
        let Some(context) = policy.context().map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        let mut cache = network
            .device
            .lock()
            .map_err(|_| "VoxCPM2 device lock poisoned")?;
        let heads = network.heads();
        let stacks = network.stacks();
        if matches!(*cache, Cache::Cold) {
            match Graph::new(context, &heads, stacks, network.context_len()) {
                Ok(graph) => *cache = Cache::Ready(Box::new(graph)),
                Err(error) => {
                    // Smaller devices can still execute individual projections.
                    // There is no replay or change of backend part-way through a stack.
                    eprintln!("VoxCPM2 resident graph unavailable ({error}), using host-driven projections");
                    *cache = Cache::Unsupported;
                }
            }
        }
        if matches!(*cache, Cache::Unsupported) {
            return Ok(None);
        }
        Ok(Some(Self {
            cache,
            heads,
            stacks,
            policy,
            positions: [0; 2],
        }))
    }

    fn execute(
        &mut self,
        scope: &str,
        rows: usize,
        f: impl FnOnce(&Graph) -> Result<Vec<f32>>,
    ) -> std::result::Result<Vec<f32>, String> {
        let Cache::Ready(graph) = &*self.cache else {
            return Err("VoxCPM2 device session is invalid".into());
        };
        match f(graph) {
            Ok(output) if output.iter().all(|x| x.is_finite()) => {
                self.policy.trace(scope, UsedBackend::Vulkan, rows);
                Ok(output)
            }
            result => {
                *self.cache = Cache::Cold;
                Err(match result {
                    Err(error) => format!("VoxCPM2 {scope}: {error}"),
                    Ok(_) => format!("Non-finite VoxCPM2 {scope} output"),
                })
            }
        }
    }

    pub(crate) fn project(
        &mut self,
        layer: &Linear<'a>,
        input: &[f32],
        rows: usize,
    ) -> std::result::Result<Vec<f32>, String> {
        let index = self
            .heads
            .iter()
            .position(|&item| std::ptr::eq(item, layer))
            .ok_or("Unbound VoxCPM2 projection")?;
        if !(1..=PREFILL_ROWS).contains(&rows)
            || input.len() != rows * layer.n_in()
            || input.iter().any(|x| !x.is_finite())
        {
            return Err("Invalid VoxCPM2 projection input".into());
        }
        self.execute("voxcpm2.head", rows, |graph| {
            let ops = &graph.ops;
            let commands = TokenCommands::begin(ops.context())?;
            let a = &graph.arena;
            ops.record_host_write_f32(&commands, a.hidden, 0, input)?;
            graph.heads[index].record(
                ops,
                &commands,
                a.hidden,
                layer.n_in(),
                a.norm,
                layer.n_out(),
                rows,
                None,
            )?;
            let mut out = vec![0.; rows * layer.n_out()];
            ops.submit_read_f32(commands, a.norm, &mut out)?;
            if let Some(bias) = layer.bias() {
                for row in out.chunks_exact_mut(layer.n_out()) {
                    vec_add_into(bias, row);
                }
            }
            Ok(out)
        })
    }

    pub(crate) fn forward(
        &mut self,
        stack: &Stack<'a>,
        input: Vec<f32>,
        tokens: usize,
        batch: usize,
        rope: Option<&Rope>,
        causal: bool,
    ) -> std::result::Result<Vec<f32>, String> {
        let index = self
            .stacks
            .iter()
            .position(|&item| std::ptr::eq(item, stack))
            .ok_or("Unbound VoxCPM2 transformer")?;
        let rows = tokens
            .checked_mul(batch)
            .filter(|n| (1..=PREFILL_ROWS).contains(n))
            .ok_or("Invalid VoxCPM2 transformer rows")?;
        let position = self.positions.get(index).copied();
        if position.is_some() != causal
            || causal && batch != 1
            || input.len() != rows * stack.shape.width
            || input.iter().any(|x| !x.is_finite())
        {
            return Err("Invalid VoxCPM2 transformer input".into());
        }
        let scope = [
            "voxcpm2.base",
            "voxcpm2.residual",
            "voxcpm2.encoder",
            "voxcpm2.dit",
        ][index];
        let output = self.execute(scope, rows, |graph| {
            graph.forward(index, input, tokens, batch, rope, position)
        })?;
        // Only advance a successfully submitted prefix. The next request
        // overwrites slot zero and cannot observe any remaining suffix.
        if let Some(offset) = position {
            self.positions[index] = offset + tokens;
        }
        Ok(output)
    }
}

struct Arena {
    hidden: ArenaRegion,
    norm: ArenaRegion,
    rope: ArenaRegion,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    attention: ArenaRegion,
    gate: ArenaRegion,
    up: ArenaRegion,
}

impl Arena {
    fn new(width: usize, shape: StackShape) -> Self {
        let mut cursor = 0;
        let mut region = |columns| {
            let r = ArenaRegion {
                offset: cursor,
                size: PREFILL_ROWS * columns * size_of::<f32>(),
            };
            cursor = r.end();
            r
        };
        Self {
            hidden: region(width),
            norm: region(width),
            rope: region(shape.head_dim),
            q: region(shape.q_width()),
            k: region(shape.kv_width()),
            v: region(shape.kv_width()),
            attention: region(shape.q_width()),
            gate: region(shape.ffn),
            up: region(shape.ffn),
        }
    }
}

struct Layer {
    attn_norm: OperatorBindings,
    q: ResidentLinear,
    k: ResidentLinear,
    v: ResidentLinear,
    o: ResidentLinear,
    ffn_norm: OperatorBindings,
    gate: ResidentLinear,
    up: ResidentLinear,
    down: ResidentLinear,
}

fn upload(
    ops: &mut Qwen3Ops<'static>,
    buffers: &mut UploadedBuffers,
    layer: &Linear<'_>,
) -> Result<ResidentLinear> {
    let binding = layer.weight_only_binding();
    // Tiled floating-point projections preserve input-order FMA across
    // token rows. The residency helper retains native packed weights.
    ResidentLinear::upload_tiled(ops, buffers, binding.weight, binding.mode)
}

fn norm(
    ops: &mut Qwen3Ops<'static>,
    buffers: &mut UploadedBuffers,
    values: &[f32],
) -> Result<OperatorBindings> {
    ops.bind_buffers(&[buffers.upload_f32(values)?])
}

impl Layer {
    fn new(
        ops: &mut Qwen3Ops<'static>,
        buffers: &mut UploadedBuffers,
        b: &Block<'_>,
    ) -> Result<Self> {
        Ok(Self {
            attn_norm: norm(ops, buffers, &b.attn_norm)?,
            q: upload(ops, buffers, &b.q)?,
            k: upload(ops, buffers, &b.k)?,
            v: upload(ops, buffers, &b.v)?,
            o: upload(ops, buffers, &b.o)?,
            ffn_norm: norm(ops, buffers, &b.ffn_norm)?,
            gate: upload(ops, buffers, &b.gate)?,
            up: upload(ops, buffers, &b.up)?,
            down: upload(ops, buffers, &b.down)?,
        })
    }
}

struct Layers {
    shape: StackShape,
    blocks: Vec<Layer>,
    norm: OperatorBindings,
    first_kv: usize,
}

pub(crate) struct Graph {
    ops: Qwen3Ops<'static>,
    _weights: UploadedBuffers,
    cache: ExternalKv,
    arena: Arena,
    heads: Vec<ResidentLinear>,
    stacks: Vec<Layers>,
}

impl Graph {
    fn new(
        context: &'static VulkanContext,
        heads: &[&Linear<'_>],
        stacks: [&Stack<'_>; 4],
        capacity: usize,
    ) -> Result<Self> {
        require_online_attention(context)?;
        let mut linears = heads.to_vec();
        for stack in stacks {
            stack.linears(&mut linears);
        }
        let mut bytes = context.compute_stats().live_allocation_bytes;
        for layer in &linears {
            let b = layer.weight_only_binding();
            ResidentLinear::validate(context, b.weight, b.mode)?;
            bytes += b.weight.ggml_type.nbytes(layer.n_in() * layer.n_out()) as u64;
        }
        // All four shapes are pinned at load. The base stack bounds every
        // attention/FFN scratch region. Fusion takes two LM vectors as input.
        let base = stacks[0].shape;
        let arena = Arena::new(base.width * 2, base);
        let kv_layers = base.layers + stacks[1].shape.layers;
        let kv_bytes = 2 * kv_layers * capacity * base.kv_width() * size_of::<f32>();
        let norm_bytes = stacks
            .iter()
            .map(|s| (s.blocks.len() * 2 + 1) * s.shape.width * size_of::<f32>())
            .sum::<usize>();
        bytes +=
            (kv_bytes + norm_bytes + arena.up.end() + arena.hidden.size + arena.rope.size) as u64;
        if bytes > context.device_heap_bytes() {
            return Err(VulkanError::OutOfMemory);
        }
        let norms = stacks.iter().map(|s| 2 * s.blocks.len() + 1).sum::<usize>();
        let mut ops = Qwen3Ops::new_resident(
            context,
            arena.up.end(),
            linears.len() + norms + kv_layers + 1,
            arena.hidden.size + arena.rope.size,
        )?;
        ops.enable_ordered_bf16_vector();
        let cache = ExternalKv::new(&mut ops, kv_layers, capacity, base.kv_width())?;
        let mut weights = UploadedBuffers::new(context);
        let heads = heads
            .iter()
            .map(|h| upload(&mut ops, &mut weights, h))
            .collect::<Result<_>>()?;
        let mut layers = Vec::new();
        for (index, stack) in stacks.iter().enumerate() {
            let blocks = stack
                .blocks
                .iter()
                .map(|b| Layer::new(&mut ops, &mut weights, b))
                .collect::<Result<_>>()?;
            layers.push(Layers {
                shape: stack.shape,
                blocks,
                norm: norm(&mut ops, &mut weights, &stack.norm)?,
                first_kv: if index == 1 { base.layers } else { 0 },
            });
        }
        Ok(Self {
            ops,
            _weights: weights,
            cache,
            arena,
            heads,
            stacks: layers,
        })
    }

    fn forward(
        &self,
        index: usize,
        mut hidden: Vec<f32>,
        tokens: usize,
        batch: usize,
        rope: Option<&Rope>,
        position: Option<usize>,
    ) -> Result<Vec<f32>> {
        let ops = &self.ops;
        let a = &self.arena;
        let stack = &self.stacks[index];
        let shape = stack.shape;
        let width = shape.width;
        let rows = tokens * batch;
        let offset = position.unwrap_or(0);
        let commands = TokenCommands::begin(ops.context())?;
        ops.record_host_write_f32(&commands, a.hidden, 0, &hidden)?;
        if let Some(rope) = rope {
            let half = shape.head_dim / 2;
            let mut coefficients = Vec::with_capacity(rows * shape.head_dim);
            for row in 0..rows {
                let start = (offset + row % tokens) * half;
                let end = start + half;
                if end > rope.cos.len() {
                    return Err(VulkanError::UnsupportedShape(
                        "VoxCPM2 rotary position exceeds context".into(),
                    ));
                }
                coefficients.extend_from_slice(&rope.cos[start..end]);
                coefficients.extend_from_slice(&rope.sin[start..end]);
            }
            ops.record_host_write_f32(&commands, a.rope, a.hidden.size, &coefficients)?;
        }
        let spec = AttentionSpec {
            query_tokens: tokens,
            key_tokens: offset + tokens,
            query_heads: shape.heads,
            key_value_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            causal: position.is_some(),
            scale: (shape.head_dim as f32).sqrt().recip(),
        };
        let normalize = |binding| {
            ops.record_rms_norm_rows(
                &commands,
                binding,
                a.hidden,
                a.norm,
                width,
                shape.epsilon,
                rows,
                width,
                width,
            )
        };
        let linear = |projection: &ResidentLinear, input, cols, output, out| {
            projection.record(ops, &commands, input, cols, output, out, rows, None)
        };
        for (i, layer) in stack.blocks.iter().enumerate() {
            normalize(layer.attn_norm)?;
            linear(&layer.q, a.norm, width, a.q, shape.q_width())?;
            linear(&layer.k, a.norm, width, a.k, shape.kv_width())?;
            linear(&layer.v, a.norm, width, a.v, shape.kv_width())?;
            if rope.is_some() {
                ops.record_qk_norm_rope_layout_rows(
                    &commands,
                    layer.attn_norm,
                    a.q,
                    a.k,
                    shape.heads,
                    shape.kv_heads,
                    shape.head_dim,
                    a.rope,
                    shape.epsilon,
                    false,
                    false,
                    rows,
                    RopeLayout::NeoxUnfused,
                )?;
            }
            if let Some(position) = position {
                let slot = stack.first_kv + i;
                self.cache
                    .record_append(ops, &commands, slot, position, rows, a.k, a.v)?;
                self.cache
                    .record_attention(ops, &commands, slot, a.q, a.attention, spec)?;
            } else {
                // Each audio patch and each CFG branch has a separate,
                // bidirectional attention domain and restarts RoPE at zero.
                for b in 0..batch {
                    let q = b * tokens * shape.q_width() * size_of::<f32>();
                    let kv = b * tokens * shape.kv_width() * size_of::<f32>();
                    ops.record_online_attention(
                        &commands,
                        a.q.shifted(q),
                        a.k.shifted(kv),
                        a.v.shifted(kv),
                        a.attention.shifted(q),
                        spec,
                        0,
                        0,
                        shape.q_width(),
                        false,
                        false,
                    )?;
                }
            }
            linear(&layer.o, a.attention, shape.q_width(), a.norm, width)?;
            ops.record_add_rows(&commands, a.hidden, a.norm, width, rows)?;
            normalize(layer.ffn_norm)?;
            linear(&layer.gate, a.norm, width, a.gate, shape.ffn)?;
            linear(&layer.up, a.norm, width, a.up, shape.ffn)?;
            ops.record_silu_mul_rows_into(&commands, a.gate, a.up, a.gate, shape.ffn, rows, false)?;
            linear(&layer.down, a.gate, shape.ffn, a.norm, width)?;
            ops.record_add_rows(&commands, a.hidden, a.norm, width, rows)?;
        }
        normalize(stack.norm)?;
        ops.submit_read_f32(commands, a.norm, &mut hidden)?;
        Ok(hidden)
    }
}
