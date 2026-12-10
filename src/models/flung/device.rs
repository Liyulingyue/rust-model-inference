//! The FLUNG device graph runtime.
//!
//! One denoising step runs as a single command buffer: the 34 layers, the
//! final LayerNorm and the output head stay on the device, so the host only
//! uploads the block's input and reads the logits back. The weights are
//! uploaded once, when the model is loaded, and the per-step modulation
//! vectors are rewritten in place inside the arena.
//!
//! The op mapping and the memory budget are documented in
//! `docs/develop/FLUNG_GPU_GRAPH.md`.

use super::config::FlungConfig;
use super::weights::FlungWeights;
use crate::core::tensor::GGMLType;
use crate::vulkan::flung::{
    FlungBlockWeights, FlungDeviceGraph, FlungLayerBindings, FlungStepBindings, MODULATION_VECTORS,
};
use crate::vulkan::ops::{OperatorBindings, TokenCommands};
use crate::vulkan::VulkanContext;

/// The resident device graph of one FLUNG model.
pub(super) struct FlungDeviceRuntime {
    graph: FlungDeviceGraph,
    weights: FlungBlockWeights,
    steps: Vec<FlungStepBindings>,
    head_norm: OperatorBindings,
    head_dim: usize,
    d_model: usize,
    rope_theta: f64,
}

/// The rows one block covers.
///
/// The graph is sized for the rows a block can hold, so the tail block of a
/// short reply still fits.
pub(super) const BLOCK_ROWS: usize = super::config::BLOCK_SIZE;

/// The KV cache capacities the graph tries, largest first.
const CAPACITIES: [usize; 7] = [4096, 2048, 1024, 512, 256, 128, 64];

/// Build the persistent device graph, when the card can hold it.
///
/// The graph owns the block projections and the output head, so the host path
/// must not keep a second copy of them: two copies of 3.3 GB do not fit next
/// to the KV cache. The KV cache is the part that grows with the context, so
/// the capacity is the largest one the card has room for.
pub(super) fn build(
    context: &'static VulkanContext,
    config: &FlungConfig,
    weights: &FlungWeights<'_>,
) -> Result<Option<FlungDeviceRuntime>, String> {
    // The A/B switch: the per-op path stays available for the parity check.
    if std::env::var("RMI_FLUNG_DEVICE_GRAPH")
        .ok()
        .is_some_and(|value| value == "0")
    {
        return Ok(None);
    }
    // The released checkpoint's flow head is zero, so the graph skips it. A
    // checkpoint with a real flow head has to take the host path.
    if weights.flow_velocity.is_some() {
        return Ok(None);
    }
    // Only Q4_0 weights are supported: the BF16 checkpoint is 18 GB and does
    // not fit next to the KV cache on an 8 GB card.
    if weights.output_head.ggml_type() != GGMLType::Q4_0 {
        return Ok(None);
    }
    for block in &weights.blocks {
        for linear in [
            &block.qkv,
            &block.proj,
            &block.mlp_gate_up,
            &block.mlp_down,
        ] {
            if linear.ggml_type() != GGMLType::Q4_0 {
                return Ok(None);
            }
        }
    }
    let heap = context.device_heap_bytes() as usize;
    let resident = resident_bytes(config);
    let limit = context.max_storage_buffer_range();
    let requested = std::env::var("RMI_FLUNG_DEVICE_CONTEXT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    let mut candidates: Vec<usize> = match requested {
        Some(capacity) => vec![capacity],
        None => CAPACITIES.to_vec(),
    };
    // The arena is one storage buffer, so the device's range limit caps the
    // KV cache as well.
    candidates.retain(|capacity| {
        let Ok((_, budget)) = crate::vulkan::flung::plan(graph_config(config, *capacity)) else {
            return false;
        };
        budget.arena_bytes <= limit
    });
    for capacity in candidates {
        if requested.is_none() && !fits(config, resident, capacity, heap) {
            continue;
        }
        match FlungDeviceRuntime::new(context, config, weights, capacity) {
            Ok(runtime) => {
                eprintln!("[flung] device graph: {capacity} token KV cache");
                return Ok(Some(runtime));
            }
            Err(error) if requested.is_some() => return Err(error),
            Err(error) => {
                eprintln!("[flung] device graph at {capacity} tokens failed: {error}");
            }
        }
    }
    Ok(None)
}

/// Whether the card has room for the arena of this capacity.
fn fits(config: &FlungConfig, resident: usize, capacity: usize, heap: usize) -> bool {
    // The driver, the staging buffers and the descriptor pools need room of
    // their own.
    let reserve = 1024 * 1024 * 1024;
    let Ok((_, budget)) = crate::vulkan::flung::plan(graph_config(config, capacity)) else {
        return false;
    };
    budget
        .arena_bytes
        .checked_add(resident)
        .is_some_and(|total| total + reserve <= heap)
}

/// The graph configuration of one capacity.
fn graph_config(config: &FlungConfig, capacity: usize) -> crate::vulkan::flung::FlungGraphConfig {
    crate::vulkan::flung::FlungGraphConfig {
        d_model: config.d_model,
        depth: config.depth,
        n_heads: config.n_heads,
        head_dim: config.head_dim(),
        mlp_hidden: config.mlp_hidden(),
        vocab: config.vocab_size,
        rows: BLOCK_ROWS.min(capacity),
        context: capacity,
        sequence_length: capacity,
    }
}

/// The VRAM the resident weights take, on top of the graph's arena.
///
/// The graph holds the block projections and the output head. The normalized
/// embedding table (1.09 GB, BF16) is *not* resident: the device path
/// computes the expected state on the host, which is faster and gives the
/// same numbers.
fn resident_bytes(config: &FlungConfig) -> usize {
    let d = config.d_model;
    let hidden = config.mlp_hidden();
    let block = 4 * d * d + 3 * hidden * d;
    let head = d * config.vocab_size;
    let values = config.depth * block + head;
    // Q4_0 stores 32 values in 18 bytes.
    values * 18 / 32
}

impl FlungDeviceRuntime {
    /// Upload the whole model to the device.
    ///
    /// Only Q4_0 weights are supported: the BF16 checkpoint is 18 GB and does
    /// not fit next to the KV cache on an 8 GB card, and the Q4 path is the
    /// one the device graph was written for.
    pub(super) fn new(
        context: &'static VulkanContext,
        config: &FlungConfig,
        weights: &FlungWeights<'_>,
        context_tokens: usize,
    ) -> Result<Self, String> {
        let d = config.d_model;
        let hidden = config.mlp_hidden();
        let graph_config = graph_config(config, context_tokens);
        let mut graph = FlungDeviceGraph::new(context, graph_config)?;
        let mut layers = Vec::with_capacity(config.depth);
        for block in &weights.blocks {
            layers.push(Self::upload_layer(&mut graph, block, hidden)?);
        }
        let head = Self::upload_head(&mut graph, weights)?;
        let mut steps = Vec::with_capacity(config.depth);
        for layer in 0..config.depth {
            steps.push(graph.bind_step(layer).map_err(|error| error.to_string())?);
        }
        // The final LayerNorm has no modulation: its weight is one and its
        // shift is zero.
        let zeros = vec![0.0f32; d];
        let head_norm = graph
            .upload_modulated_norm(&zeros, &zeros)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            graph,
            weights: FlungBlockWeights {
                layers,
                head: head.0,
                head_transposed: head.1,
            },
            steps,
            head_norm,
            head_dim: config.head_dim(),
            d_model: d,
            rope_theta: config.rope_theta,
        })
    }

    /// The number of tokens the KV cache holds.
    pub(super) fn context_tokens(&self) -> usize {
        self.graph.config().context
    }

    /// Upload one layer's projections.
    ///
    /// The MLP is one fused projection in the checkpoint, but the SiLU-mul
    /// shader reads the gate and the up projection from two separate blocks,
    /// so the weight is split in half and projected twice.
    fn upload_layer(
        graph: &mut FlungDeviceGraph,
        block: &super::weights::Block<'_>,
        hidden: usize,
    ) -> Result<FlungLayerBindings, String> {
        let qkv = upload_q4(graph, &block.qkv, "qkv")?;
        let proj = upload_q4(graph, &block.proj, "proj")?;
        let mlp_down = upload_q4(graph, &block.mlp_down, "mlp down")?;
        let (Some(gate_bytes), Some(up_bytes)) = (
            q4_rows(&block.mlp_gate_up, 0, hidden),
            q4_rows(&block.mlp_gate_up, hidden, 2 * hidden),
        ) else {
            return Err("FLUNG MLP weight is not a Q4_0 matrix".into());
        };
        let mlp_gate = graph
            .upload_q4_weight(gate_bytes)
            .map_err(|error| error.to_string())?;
        let mlp_up = graph
            .upload_q4_weight(up_bytes)
            .map_err(|error| error.to_string())?;
        let qk_norm = graph
            .upload_qk_norm(&block.query_norm, &block.key_norm)
            .map_err(|error| error.to_string())?;
        Ok(FlungLayerBindings {
            qkv,
            proj,
            mlp_gate_up: mlp_gate,
            mlp_up,
            mlp_down,
            qk_norm,
            transposed: false,
        })
    }

    /// Upload the output head.
    fn upload_head(
        graph: &mut FlungDeviceGraph,
        weights: &FlungWeights<'_>,
    ) -> Result<(OperatorBindings, bool), String> {
        let head = upload_q4(graph, &weights.output_head, "output head")?;
        Ok((head, false))
    }

    /// Run one block on the device.
    ///
    /// `input` is the residual stream the block starts from, `positions` the
    /// absolute position of every row and `past` the number of tokens already
    /// in the KV cache. `modulation` holds one block of six vectors per
    /// layer: the two norm weights (`1 + scale`), the two norm shifts and the
    /// two residual gates (`gate - 1`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        input: &[f32],
        positions: &[usize],
        past: usize,
        modulation: &[Vec<f32>],
        need_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let graph = &self.graph;
        let rows = positions.len();
        let profile = std::env::var_os("RMI_FLUNG_PROFILE").is_some();
        let started = std::time::Instant::now();
        if input.len() != rows * self.d_model {
            return Err("FLUNG device block input has the wrong width".into());
        }
        if modulation.len() != self.steps.len() {
            return Err("FLUNG device block modulation has the wrong depth".into());
        }
        graph
            .write_input(input)
            .map_err(|error| error.to_string())?;
        graph
            .write_rope(positions, self.head_dim, self.rope_theta)
            .map_err(|error| error.to_string())?;
        // The layers' modulation blocks are neighbours in the arena, so the
        // whole step is one upload.
        let mut flat = Vec::with_capacity(modulation.len() * MODULATION_VECTORS * self.d_model);
        for values in modulation {
            flat.extend_from_slice(values);
        }
        graph
            .write_modulation_step(&flat)
            .map_err(|error| error.to_string())?;
        let uploaded = started.elapsed().as_secs_f64();
        let context = self.graph.context();
        let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
        graph
            .record_block(
                &commands,
                past,
                rows,
                &self.weights,
                &self.steps,
                self.head_norm,
                need_logits,
            )
            .map_err(|error| error.to_string())?;
        let recorded = started.elapsed().as_secs_f64();
        commands
            .submit_and_wait()
            .map_err(|error| error.to_string())?;
        let submitted = started.elapsed().as_secs_f64();
        if !need_logits {
            return Ok(Vec::new());
        }
        let mut logits = vec![0.0f32; rows * self.graph.config().vocab];
        graph
            .read_region(graph.layout().logits, &mut logits)
            .map_err(|error| error.to_string())?;
        if profile {
            eprintln!(
                "[flung-profile] device upload={uploaded:.3}s record={:.3}s submit={:.3}s read={:.3}s",
                recorded - uploaded,
                submitted - recorded,
                started.elapsed().as_secs_f64() - submitted
            );
        }
        Ok(logits)
    }
}

/// Upload one Q4_0 projection.
fn upload_q4(
    graph: &mut FlungDeviceGraph,
    linear: &crate::ops::nn::Linear<'_>,
    label: &str,
) -> Result<OperatorBindings, String> {
    if linear.ggml_type() != GGMLType::Q4_0 {
        return Err(format!(
            "FLUNG {label} projection is {:?}; the device graph needs Q4_0",
            linear.ggml_type()
        ));
    }
    let bytes = linear
        .weight_bytes()
        .ok_or_else(|| format!("FLUNG {label} projection has no device weight"))?;
    graph
        .upload_q4_weight(bytes)
        .map_err(|error| format!("FLUNG {label} projection: {error}"))
}

/// The bytes of one band of output rows of a Q4_0 weight.
///
/// A Q4_0 row is `n_in / 32` blocks of 18 bytes, so a band of rows is a
/// contiguous slice of the stored weight.
fn q4_rows<'a>(
    linear: &'a crate::ops::nn::Linear<'_>,
    first_row: usize,
    last_row: usize,
) -> Option<&'a [u8]> {
    let bytes = linear.weight_bytes()?;
    let rows = linear.n_out();
    if last_row > rows {
        return None;
    }
    let row_bytes = bytes.len() / rows;
    let start = first_row.checked_mul(row_bytes)?;
    let end = last_row.checked_mul(row_bytes)?;
    bytes.get(start..end)
}
