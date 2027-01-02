//! The looped language model session.
//!
//! The upstream runs the physical stack as
//! `0..prelude + (prelude..prelude+core) x depth + (prelude+core..physical)`
//! and injects the boundary state at the start of every core block:
//!
//! * the **first** core block throws the prelude's hidden state away and
//!   starts from the position table, keeping the write it computed;
//! * every **later** core block decays the previous block's output and adds
//!   the same write.
//!
//! The write is `linear(hidden + residual, projection) * scale`, computed once
//! per forward pass. The trunk keeps one weight set per physical layer and
//! one cache slot per logical visit, so the physical layer selects the weights
//! and the visit selects the KV and recurrent state.
//!
//! **The arithmetic follows the upstream, not llama.cpp.** The declared
//! reference of this architecture is the upstream implementation, so the
//! trunk runs with one of its llama.cpp contracts switched off: the BF16
//! matrices multiply float32 activations instead of narrowing them first
//! ([`load_upstream_weight`]). `sensenova_loop` makes the same choice for
//! the same reason.
//!
//! Two environment variables serve the parity work and are inert otherwise:
//! `RMI_ACE_TRACE` prints the last row's residual stream at every visit and
//! `RMI_ACE_LAYER_DUMP=<path>` appends it as float32, which is what the
//! per-visit error against the reference was measured on.

use crate::core::scratchpad::KvCache;
use crate::core::tensor::{load_f32_tensor_flat, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::models::qwen35::trunk::forward::RecurrentInput;
use crate::models::qwen35::trunk::session::HybridTrunkModel;
use crate::models::qwen35::trunk::weights::load_weight;
use crate::models::qwen35::trunk::{HybridTrunk, Qwen35Scratchpad};
use crate::ops::kernel::Weight;

use super::state;
use super::{inject, AceMusicConfig, Injection, LOOP_PREFIX};

/// Load a matrix with **float32 activations**.
///
/// The trunk's own loader gives every BF16 matrix llama.cpp's activation and
/// accumulation contract: the activations are narrowed to BF16 before the
/// projection. That is the right arithmetic while llama.cpp is the
/// reference. Against the upstream's float32 it leaves about a thousandth of
/// the residual stream's norm at every visit, and a logit error of several
/// units at the steps that score a large-output token -- enough to flip a
/// greedy pick whose top two are that close. With float32 activations the
/// engine stays within two millionths of the reference at every visit.
pub(crate) fn load_upstream_weight<'a>(
    source: &'a dyn TensorSource,
    name: &str,
) -> Option<Weight<'a>> {
    let mut weight = load_weight(source, name)?;
    if source.tensor_info(name)?.ggml_type == GGMLType::BF16 {
        weight.kernel = Box::new(crate::ops::kernel::bf16::BF16Kernel::new(
            source.tensor_slice(name)?,
        ));
    }
    Some(weight)
}

/// The looped language model.
pub struct AceMusicModel<'a> {
    pub(crate) trunk: HybridTrunk<'a>,
    config: AceMusicConfig,
    /// The loop's write projection, a width-by-width matrix.
    projection: Weight<'a>,
    /// `softplus(dt_bias)`: the per-channel scale of the write.
    scale: Vec<f32>,
    /// `exp(-softplus(dt_bias) * exp(log_a))`: the per-channel decay.
    decay: Vec<f32>,
    /// The visits that start a core block, where the injection runs.
    core_starts: Vec<usize>,
    /// The initial recurrent state: one row per position.
    initial_state: Vec<f32>,
    /// The number of positions the table covers.
    capacity: usize,
}

/// `softplus(x) = log(1 + exp(x))`, the stable form for large `x`.
fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else if value < -20.0 {
        value.exp()
    } else {
        (1.0 + value.exp()).ln()
    }
}

/// Print one node of the forward pass: the last row's norm and its first
/// values.
///
/// The parity work compares the engine against the torch reference node by
/// node, and the reference's nodes are the last row of every layer, so the
/// trace prints the same row.
fn trace_state(hidden: &[f32], rows: usize, width: usize, label: &str) {
    let last = &hidden[(rows - 1) * width..rows * width];
    let norm: f32 = last.iter().map(|value| value * value).sum::<f32>().sqrt();
    let head: Vec<f32> = last.iter().take(4).copied().collect();
    eprintln!("[ace-trace] {label} norm {norm:.6} last {head:?}");
}

/// Append the last row's residual stream to the layer dump, as float32.
fn dump_row(file: &mut std::fs::File, hidden: &[f32], rows: usize, width: usize) {
    use std::io::Write;

    let last = &hidden[(rows - 1) * width..rows * width];
    for value in last {
        let _ = file.write_all(&value.to_le_bytes());
    }
}

impl<'a> AceMusicModel<'a> {
    /// Load the language model and the loop's parameters.
    ///
    /// The initial state table is built later: its size is the KV cache's
    /// capacity, which the caller knows once the model is loaded. Use
    /// [`AceMusicModel::set_capacity`] before the first forward pass.
    pub fn from_source(source: &'a dyn TensorSource) -> Result<Self, String> {
        let config = AceMusicConfig::from_source(source)?;
        let width = config.trunk.n_embd;

        let projection = load_upstream_weight(source, &format!("{LOOP_PREFIX}projection.weight"))
            .ok_or_else(|| format!("Missing {LOOP_PREFIX}projection.weight"))?;
        if projection.n_in != width || projection.n_out != width {
            return Err(format!(
                "{LOOP_PREFIX}projection.weight is {}x{}, expected {width}x{width}",
                projection.n_in, projection.n_out
            ));
        }
        let log_a = load_f32_tensor_flat(source, &format!("{LOOP_PREFIX}log_a"), width)?;
        let dt_bias = load_f32_tensor_flat(source, &format!("{LOOP_PREFIX}dt_bias"), width)?;
        if log_a.len() != width || dt_bias.len() != width {
            return Err(format!(
                "{LOOP_PREFIX}log_a and {LOOP_PREFIX}dt_bias must have {width} entries"
            ));
        }
        let scale: Vec<f32> = dt_bias.iter().copied().map(softplus).collect();
        let decay: Vec<f32> = dt_bias
            .iter()
            .zip(log_a.iter())
            .map(|(bias, log_a)| (-softplus(*bias) * log_a.exp()).exp())
            .collect();

        // The trunk keeps the physical stack; the config is then expanded to
        // the logical visits, so the KV cache gets a slot per visit.
        let mut trunk_config = config.trunk.clone();
        let mut trunk = HybridTrunk::load_trunk_with(
            source,
            trunk_config.clone(),
            false,
            load_upstream_weight,
        )?;
        trunk_config.is_recurrent = config
            .plan
            .visits
            .iter()
            .map(|&physical| config.trunk.is_recurrent[physical])
            .collect();
        trunk_config.n_layer = config.plan.len();
        trunk.config = trunk_config;

        Ok(Self {
            trunk,
            core_starts: config.plan.core_starts(),
            config,
            projection,
            scale,
            decay,
            initial_state: Vec::new(),
            capacity: 0,
        })
    }

    /// Size the initial state table.
    ///
    /// `capacity` is the number of token positions the table has to cover;
    /// it is the KV cache's capacity.
    pub fn set_capacity(&mut self, capacity: usize) {
        if capacity == self.capacity {
            return;
        }
        let width = self.config.trunk.n_embd;
        self.initial_state = state::initial_state(self.config.state_seed, capacity, width);
        self.capacity = capacity;
    }

    /// The package's contract.
    pub fn config(&self) -> &AceMusicConfig {
        &self.config
    }

    /// The trunk as a plain Qwen3.5 stack, for probes only.
    ///
    /// The device session is built from a plan of visits and refuses a trunk
    /// whose visit count is not its cache layout, so a probe that wants the
    /// forward cost of these weights on the device has to hand it the
    /// physical layers with the loop's expansion undone: the layer count,
    /// and the recurrence of each layer as the physical layer sees it (the
    /// loop's `is_recurrent` is indexed by *visit*). The model is no longer
    /// the loop after this; the probe measures the loop first.
    #[cfg(all(test, feature = "vulkan"))]
    pub(crate) fn trunk_as_plain_stack(&mut self) -> &mut HybridTrunk<'a> {
        let physical = self.trunk.layers.len();
        if self.trunk.config.n_layer == physical && self.trunk.config.is_recurrent.len() == physical
        {
            // Already undone.
            return &mut self.trunk;
        }
        let mut is_recurrent = Vec::with_capacity(physical);
        for layer in 0..physical {
            let visit = self
                .config
                .plan
                .first_occurrence(layer)
                .expect("every physical layer is visited");
            is_recurrent.push(self.trunk.config.is_recurrent[visit]);
        }
        self.trunk.config.n_layer = physical;
        self.trunk.config.is_recurrent = is_recurrent;
        &mut self.trunk
    }

    /// Whether a logical visit starts a core block.
    ///
    /// The upstream wraps the layers whose *physical* index is the core's
    /// first one (`flash_loop.py`: `physical == CORE[0]`), so the boundary
    /// runs at the first visit of every core block and nowhere else. The
    /// coda's first visit carries the same physical index pattern but is not
    /// a core block, so the depth bounds the search.
    fn starts_core(&self, visit: usize) -> bool {
        self.core_starts.contains(&visit)
    }

    /// The orthogonal epsilon, or `None` for the additive injection.
    fn epsilon(&self) -> Option<f32> {
        match self.config.injection {
            Injection::Orthogonal => Some(self.config.ortho_eps),
            Injection::Additive => None,
        }
    }

    /// The write of the first core block: `linear(hidden, projection) * scale`.
    fn compute_write(
        &self,
        hidden: &[f32],
        rows: usize,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
    ) -> Result<Vec<f32>, String> {
        let width = self.config.trunk.n_embd;
        let mut write = vec![0.0f32; rows * width];
        for row in 0..rows {
            let input = &hidden[row * width..(row + 1) * width];
            let output = &mut write[row * width..(row + 1) * width];
            self.projection.quantize_and_matmul_with_scratch(
                input,
                &mut scratch.q8k_buf,
                &mut scratch.q8_buf,
                &mut scratch.scale_buf,
                output,
                pool,
            );
        }
        for row in 0..rows {
            let scale = &self.scale;
            for (value, factor) in write[row * width..(row + 1) * width]
                .iter_mut()
                .zip(scale.iter())
            {
                *value *= factor;
            }
        }
        Ok(write)
    }

    /// The initial state rows of the tokens in this forward pass.
    fn state_rows(&self, positions: &[[usize; 4]], rows: usize) -> Result<Vec<f32>, String> {
        let width = self.config.trunk.n_embd;
        let mut state = vec![0.0f32; rows * width];
        for row in 0..rows {
            let position = positions[row][0];
            if position >= self.capacity {
                return Err(format!(
                    "ACE-Music position {position} is outside the initial state table ({} positions)",
                    self.capacity
                ));
            }
            state[row * width..(row + 1) * width]
                .copy_from_slice(&self.initial_state[position * width..(position + 1) * width]);
        }
        Ok(state)
    }

    /// The boundary at the top of a core block, on the host: the residual
    /// stream comes in, the injected state goes out. Both paths call it --
    /// the CPU loop from `forward_at`, the device loop through the session's
    /// cut -- so the arithmetic is one piece of code.
    ///
    /// The first core block starts from the position table; the later ones
    /// decay the previous block's output. Both add the write the first
    /// block computed, which is what `write` carries between them.
    #[allow(clippy::too_many_arguments)]
    fn apply_boundary(
        &self,
        visit: usize,
        hidden: &[f32],
        rows: usize,
        positions: &[[usize; 4]],
        write: &mut Option<Vec<f32>>,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
    ) -> Result<Vec<f32>, String> {
        let mut state = if write.is_some() {
            hidden.to_vec()
        } else {
            *write = Some(self.compute_write(hidden, rows, scratch, pool)?);
            self.state_rows(positions, rows)?
        };
        inject(
            &mut state,
            write.as_ref().expect("the write is set"),
            &self.decay,
            self.epsilon(),
        )?;
        Ok(state)
    }
}

impl<'m> HybridTrunkModel<'m> for AceMusicModel<'m> {
    fn trunk(&self) -> &HybridTrunk<'m> {
        &self.trunk
    }

    fn forward_at(
        &mut self,
        rows: usize,
        base_position: usize,
        kv_cache: &mut KvCache,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
        positions: &[[usize; 4]],
    ) -> Result<Vec<f32>, String> {
        let trunk = &self.trunk;
        let width = trunk.config.n_embd;
        if rows == 0 || positions.len() != rows {
            return Err("Invalid ACE-Music forward rows/positions".into());
        }
        let mut hidden = scratch.x[..rows * width].to_vec();
        let mut write: Option<Vec<f32>> = None;
        let trace = std::env::var_os("RMI_ACE_TRACE").is_some();
        // The per-layer dump the parity work compares with the reference's:
        // the last row's residual stream at the top of every visit.
        let mut layer_dump = std::env::var_os("RMI_ACE_LAYER_DUMP").map(|path| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap()
        });

        for (visit, &physical) in self.config.plan.visits.iter().enumerate() {
            let layer = &trunk.layers[physical];

            // The per-visit capture: the residual stream at the top of the
            // visit is the layer's input, which is what the DSpark draft
            // reads. The slot index is the *visit*, not the physical layer:
            // the draft's taps name the loop's logical visits.
            if scratch.layer_capture_active {
                if let Some(slot) = scratch.layer_capture_at.get(visit).copied().flatten() {
                    let at = slot * rows * width;
                    let end = at + rows * width;
                    if end <= scratch.layer_capture_hidden.len() {
                        scratch.layer_capture_hidden[at..end]
                            .copy_from_slice(&hidden[..rows * width]);
                    }
                }
            }

            if trace {
                trace_state(
                    &hidden,
                    rows,
                    width,
                    &format!("visit {visit} physical {physical}"),
                );
            }
            if let Some(file) = layer_dump.as_mut() {
                dump_row(file, &hidden, rows, width);
            }

            if self.starts_core(visit) {
                let state = self
                    .apply_boundary(visit, &hidden, rows, positions, &mut write, scratch, pool)?;
                if trace {
                    trace_state(&state, rows, width, &format!("injected at visit {visit}"));
                }
                hidden = state;
            }

            for is_ffn in [false, true] {
                let norm = if is_ffn {
                    &layer.attn_post_norm
                } else {
                    &layer.attn_norm
                };
                let mut branch = hidden.clone();
                for row in branch.chunks_exact_mut(width) {
                    crate::ops::rms_norm_inplace(row, norm, trunk.config.norm_eps);
                }
                if trace {
                    trace_state(
                        &branch,
                        rows,
                        width,
                        &format!("visit {visit} normed branch"),
                    );
                }
                let output = if is_ffn {
                    trunk.forward_ffn_parallel(layer, &branch, rows, scratch, pool, false);
                    scratch.buf[..rows * width].to_vec()
                } else if trunk.config.is_recurrent[visit] {
                    trunk.forward_recurrent_layer(
                        physical,
                        visit,
                        RecurrentInput::Project(&branch),
                        rows,
                        scratch,
                        pool,
                        false,
                        // The package keeps the native HF layout: every value
                        // head repeats its key head, which is the layout the
                        // trunk reads with `repeat_interleave` off.
                        false,
                        // The upstream's runtime adds the epsilon to the sum
                        // of squares; the trunk's default floors the norm
                        // with it (llama.cpp's formula).
                        Some(super::upstream_l2_norm),
                        // The parity trace needs the recurrent layer's
                        // nodes; the trace is inert without its environment
                        // variable.
                        #[cfg(feature = "parity-trace")]
                        true,
                    )?
                } else {
                    trunk.forward_dense_attn_layer_with(
                        layer,
                        physical,
                        visit,
                        trunk.config.n_layer,
                        &branch,
                        rows,
                        kv_cache,
                        scratch,
                        pool,
                        positions,
                        Some(base_position),
                        true,
                        None,
                        None,
                        false,
                        #[cfg(feature = "parity-trace")]
                        true,
                    )
                };
                crate::ops::vec_add_into(&output, &mut hidden);
                if trace {
                    trace_state(
                        &output,
                        rows,
                        width,
                        &format!("visit {visit} branch output"),
                    );
                }
            }
        }

        scratch.x[..rows * width].copy_from_slice(&hidden);
        for row in hidden.chunks_exact_mut(width) {
            crate::ops::rms_norm_inplace(row, &trunk.output_norm, trunk.config.norm_eps);
        }
        scratch.normed_buf[..rows * width].copy_from_slice(&hidden);
        let mut logits = vec![0.0f32; trunk.config.vocab_size];
        if scratch.collect_all_logits && rows > 1 {
            // Every row's logits in one projection: the vocabulary matrix
            // is 1.1 GB in Q8_0, and projecting the rows one at a time
            // reads it once per row. The batched kernel reads it once and
            // serves the rows from the tile, and its values are the
            // per-row kernel's.
            let normed = &hidden[..rows * width];
            scratch
                .logits_rows
                .resize(rows * trunk.config.vocab_size, 0.0);
            scratch
                .prepared
                .prepare(
                    normed,
                    rows,
                    width,
                    trunk.output_weight.needs_q8_0_activation(),
                    trunk.output_weight.uses_q8_k(),
                )
                .map_err(|error| format!("ACE-Music output projection shape: {error}"))?;
            scratch
                .prepared
                .matmul(&trunk.output_weight, normed, &mut scratch.logits_rows, pool)
                .map_err(|error| format!("ACE-Music output projection: {error}"))?;
            let vocab = trunk.config.vocab_size;
            logits.copy_from_slice(&scratch.logits_rows[(rows - 1) * vocab..rows * vocab]);
            scratch.logits_rows_collected = true;
        } else {
            scratch.logits_rows_collected = false;
            trunk.output_weight.quantize_and_matmul_with_scratch(
                &hidden[(rows - 1) * width..],
                &mut scratch.q8k_buf,
                &mut scratch.q8_buf,
                &mut scratch.scale_buf,
                &mut logits,
                pool,
            );
        }
        Ok(logits)
    }

    #[cfg(feature = "vulkan")]
    fn supports_vulkan(&self) -> bool {
        // The loop runs on the device: the visits are the device session's
        // plan and the injection at each core block's start is a host cut
        // (see `device_loop`). Measured on an RTX 3060 Ti: the device needs
        // 40 ms a token against the CPU loop's 115 ms.
        //
        // It is **off by default** because the numbers are not yet the
        // repository's: the device's recurrent layer and the CPU's part
        // company at one row of one layer, and the loop's 32 visits amplify
        // that into a visible difference in the logits (the greedy token
        // still agrees at every step of the gate). `RMI_ACE_LM_DEVICE=1`
        // turns the device path on for the experiment and for the gate;
        // TODO-143 carries the gap and what it needs.
        std::env::var_os("RMI_ACE_LM_DEVICE").is_some()
    }
    #[cfg(feature = "vulkan")]
    fn device_loop(&self) -> Option<crate::vulkan::qwen35::HostCutLoop<'_>> {
        Some(crate::vulkan::qwen35::HostCutLoop {
            plan: &self.config.plan.visits,
            cuts: &self.core_starts,
            // The recurrent layers' q/k norm is the upstream's formula on the
            // CPU path (`upstream_l2_norm`), and the dense layers apply mRoPE
            // interleaved; the device has to use both too.
            add_norm_epsilon: true,
            interleaved_mrope: true,
        })
    }
    #[cfg(feature = "vulkan")]
    fn loop_boundary(
        &mut self,
        visit: usize,
        hidden: &mut [f32],
        rows: usize,
        positions: &[[usize; 4]],
        write: &mut Option<Vec<f32>>,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
    ) -> Result<(), String> {
        debug_assert!(self.starts_core(visit), "the cuts are the core starts");
        // The same trace the CPU loop prints at the visit, so the two
        // paths can be compared at the cuts.
        let trace = std::env::var_os("RMI_ACE_TRACE").is_some();
        if trace {
            trace_state(
                hidden,
                rows,
                self.config.trunk.n_embd,
                &format!("visit {visit} physical {}", self.config.plan.visits[visit]),
            );
        }
        let state = self.apply_boundary(visit, hidden, rows, positions, write, scratch, pool)?;
        if trace {
            trace_state(
                &state,
                rows,
                self.config.trunk.n_embd,
                &format!("injected at visit {visit}"),
            );
        }
        hidden.copy_from_slice(&state);
        Ok(())
    }
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod session_tests;
