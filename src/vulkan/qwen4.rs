//! Experimental mixed execution of Qwen4's stateless output graph.
//!
//! The CPU owns the trunk, all mixed hidden rows and all sequence state.
//! These explicit Auto opt-ins are not a full-model Vulkan session.

use crate::compute::{ComputePolicy, UsedBackend};
use crate::models::qwen35::trunk::trace;
use crate::models::qwen35::trunk::HybridTrunk;
use crate::ops::kernel::Weight;
use crate::vulkan::ops::{
    qwen4_attn::{AttentionLayerInput, AttentionRuntime},
    qwen4_gdn::{GdnLayerInput, GdnShape},
    qwen4_hc::{HcLayerRuntime, HcRuntime, MixerInput},
    qwen4_moe::{MoeLayerInput, MoeRuntime},
    BatchedLinearRuntime, GpuMatmulSpec, GpuWeightFormat,
};
use crate::vulkan::VulkanContext;

/// The mixer weights of every layer, in the order the chain records them.
///
/// Two mixers per layer: the attention mixer first, the feed-forward mixer
/// second. The layer index `il` owns `il * 2` and `il * 2 + 1`.
pub(crate) fn hc_mixer_inputs<'a>(
    trunk: &'a HybridTrunk<'a>,
) -> Result<Vec<MixerInput<'a>>, String> {
    let mut mixers = Vec::new();
    for layer in &trunk.layers {
        let ql = layer.qwen4.as_ref().ok_or("missing Qwen4 layer weights")?;
        mixers.push(MixerInput {
            gamma: &ql.hc_attn_norm,
            down: &ql.hc_attn_down,
            up: &ql.hc_attn_up,
            inject: Some(&ql.hc_attn_inject),
        });
        mixers.push(MixerInput {
            gamma: &ql.hc_ffn_norm,
            down: &ql.hc_ffn_down,
            up: &ql.hc_ffn_up,
            inject: Some(&ql.hc_ffn_inject),
        });
    }
    Ok(mixers)
}

/// The attention projections of every layer.
///
/// A recurrent layer has no dense attention, so it gets no entry.
pub(crate) fn attention_inputs<'a>(
    trunk: &'a HybridTrunk<'a>,
) -> Vec<Option<AttentionLayerInput<'a>>> {
    trunk
        .layers
        .iter()
        .map(|layer| match (&layer.wq, &layer.wk, &layer.wv) {
            (Some(q), Some(k), Some(v)) => Some(AttentionLayerInput { q, k, v }),
            _ => None,
        })
        .collect()
}

/// The routed expert tables of every layer.
pub(crate) fn moe_inputs<'a>(trunk: &'a HybridTrunk<'a>) -> Result<Vec<MoeLayerInput<'a>>, String> {
    let mut layers = Vec::with_capacity(trunk.layers.len());
    // The shared expert's weights stay off the device while the host owns
    // the shared term: 137 MB and 164 descriptor sets for a path that is
    // not taken.
    let shared = crate::vulkan::qwen4_chain::shared_expert_on_device();
    for layer in &trunk.layers {
        let moe = layer.moe.as_ref().ok_or("missing Qwen4 routed experts")?;
        let mut input = MoeLayerInput::from_weights(moe).map_err(|e| e.to_string())?;
        if !shared {
            input.shared_gate = None;
            input.shared_up = None;
            input.shared_down = None;
            input.shared_gate_inp = None;
        } else if !(crate::vulkan::qwen4_chain::shared_expert_on_device()
            && crate::vulkan::qwen4_chain::shared_scale_on_device())
        {
            // The F32 gate is only on the device when the device scales
            // the shared term: otherwise the host computes the gate.
            input.shared_gate_inp = None;
        }
        layers.push(input);
    }
    Ok(layers)
}

/// The recurrent layers' weights and shapes, for the device chain.
///
/// The recurrent layers are the ones with a state: they keep a convolution
/// state and a scan state, and the device keeps both.
pub(crate) fn gdn_inputs<'a>(
    trunk: &'a HybridTrunk<'a>,
) -> Result<(GdnShape, Vec<GdnLayerInput<'a>>), String> {
    let config = &trunk.config;
    let shape = GdnShape {
        n_embd: config.n_embd,
        conv_dim: config.conv_dim(),
        key_dim: config.key_dim(),
        value_dim: config.value_dim(),
        d_conv: config.ssm_d_conv,
        n_group: config.ssm_n_group,
        dt_rank: config.ssm_dt_rank,
        head_v_dim: config.ssm_d_inner / config.ssm_dt_rank,
        eps: config.norm_eps,
        layer_count: config
            .is_recurrent
            .iter()
            .filter(|recurrent| **recurrent)
            .count(),
    };
    let mut layers = Vec::new();
    for (index, layer) in trunk.layers.iter().enumerate() {
        if !config.is_recurrent[index] {
            continue;
        }
        layers.push(GdnLayerInput {
            qkv: layer.wqkv.as_ref().ok_or("missing recurrent QKV weight")?,
            gate: layer
                .wqkv_gate
                .as_ref()
                .ok_or("missing recurrent gate weight")?,
            beta: layer
                .ssm_beta
                .as_ref()
                .ok_or("missing recurrent beta weight")?,
            alpha: layer
                .ssm_alpha
                .as_ref()
                .ok_or("missing recurrent alpha weight")?,
            output: layer
                .ssm_out
                .as_ref()
                .ok_or("missing recurrent output weight")?,
            conv: layer
                .ssm_conv1d
                .as_ref()
                .ok_or("missing recurrent convolution weight")?,
            dt: layer.ssm_dt.as_ref().ok_or("missing recurrent step size")?,
            a: layer.ssm_a.as_ref().ok_or("missing recurrent decay")?,
            norm: layer
                .ssm_norm
                .as_ref()
                .ok_or("missing recurrent output normalization")?,
        });
    }
    Ok((shape, layers))
}

/// The in-layer hyper-connection adapter.
///
/// It is separate from [`VulkanOutput`] because the two answer different
/// questions: the output adapter projects the last mixed row, while this one
/// owns the residual that the layer stack mixes and folds back. A session may
/// use both.
pub(crate) struct VulkanLayers {
    context: &'static VulkanContext,
    runtime: Option<Box<HcLayerRuntime>>,
    /// Set once the device path gave up; the host then owns the residual.
    disabled: bool,
}

impl VulkanLayers {
    /// Build the adapter when the opt-in asks for it.
    pub(crate) fn for_session(policy: ComputePolicy) -> Option<Self> {
        if policy != ComputePolicy::Auto {
            return None;
        }
        if std::env::var("RMI_QWEN4_VULKAN_HC_LAYERS").as_deref() != Ok("1") {
            return None;
        }
        let context = match policy.context() {
            Ok(Some(context)) => context,
            Ok(None) => {
                eprintln!("[Qwen4 Vulkan HC layers] CPU fallback: no Vulkan device");
                return None;
            }
            Err(error) => {
                eprintln!("[Qwen4 Vulkan HC layers] CPU fallback: {error}");
                return None;
            }
        };
        Some(Self {
            context,
            runtime: None,
            disabled: false,
        })
    }

    /// Upload the mixer weights and build the device runtime.
    pub(crate) fn init(&mut self, trunk: &HybridTrunk<'_>, rows: usize) -> Result<(), String> {
        if self.disabled {
            return Err("the in-layer device path is disabled".into());
        }
        if self.runtime.is_some() {
            return Ok(());
        }
        let config = &trunk.config;
        let q4 = config.qwen4.as_ref().ok_or("missing Qwen4 config")?;
        let mixers = hc_mixer_inputs(trunk)?;
        let runtime = HcLayerRuntime::new(
            self.context,
            rows,
            q4.hc,
            config.n_embd,
            config.norm_eps,
            &mixers,
        )
        .map_err(|e| e.to_string())?;
        self.runtime = Some(Box::new(runtime));
        Ok(())
    }

    /// Give up the device path; the host owns the residual from here on.
    pub(crate) fn disable(&mut self, reason: &str) {
        if !self.disabled {
            eprintln!("[Qwen4 Vulkan HC layers] disabled: {reason}");
        }
        self.disabled = true;
        self.runtime = None;
    }

    fn runtime(&mut self) -> Result<&mut HcLayerRuntime, String> {
        if self.disabled {
            return Err("the in-layer device path is disabled".into());
        }
        self.runtime
            .as_mut()
            .map(|runtime| runtime.as_mut())
            .ok_or("the in-layer device runtime is not built".into())
    }

    /// Seed the device residual with the token embedding.
    pub(crate) fn init_res(&mut self, rows: usize, embedding: &[f32]) -> Result<(), String> {
        self.runtime()?
            .init_res(rows, embedding)
            .map_err(|e| e.to_string())
    }

    /// Mix the residual into the block input of mixer `mixer`.
    pub(crate) fn mix(&mut self, rows: usize, mixer: usize) -> Result<Vec<f32>, String> {
        let started = std::time::Instant::now();
        let mixed = self
            .runtime()?
            .mix(rows, mixer)
            .map_err(|e| e.to_string())?;
        ComputePolicy::Auto.trace("qwen4.hc_layers", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.hc_layers mixer={mixer} backend=Vulkan rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(mixed)
    }

    /// Fold the block output back into the device residual.
    pub(crate) fn combine(&mut self, rows: usize, block: &[f32]) -> Result<(), String> {
        let started = std::time::Instant::now();
        self.runtime()?
            .combine(rows, block)
            .map_err(|e| e.to_string())?;
        ComputePolicy::Auto.trace("qwen4.hc_layers", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.hc_layers combine rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }

    /// Fold the block output into the residual and mix the next block input.
    pub(crate) fn combine_and_mix(
        &mut self,
        rows: usize,
        block: &[f32],
        mixer: usize,
    ) -> Result<Vec<f32>, String> {
        let started = std::time::Instant::now();
        let mixed = self
            .runtime()?
            .combine_and_mix(rows, block, mixer)
            .map_err(|e| e.to_string())?;
        ComputePolicy::Auto.trace("qwen4.hc_layers", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.hc_layers combine+mix mixer={mixer} backend=Vulkan rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(mixed)
    }

    /// Read the device residual back for the paths that need it on the host.
    pub(crate) fn read_res(&mut self, rows: usize) -> Result<Vec<f32>, String> {
        self.runtime()?.read_res(rows).map_err(|e| e.to_string())
    }

    /// Write the host residual back after the host changed it.
    pub(crate) fn write_res(&mut self, rows: usize, residual: &[f32]) -> Result<(), String> {
        self.runtime()?
            .write_res(rows, residual)
            .map_err(|e| e.to_string())
    }
}

/// The device adapter for the attention projections.
///
/// The queries, the keys and the values are the bulk of a layer's
/// traffic: 730 MB per token for the whole model, and 24 ms of the host's
/// decode, because the host dequantises the Q8_0 blocks before every
/// multiply. The device does the same dot product with an int8 pipeline.
///
/// Only the projections move. The normalisation, the rotary embedding, the
/// key-value cache and the reduction over the cache stay on the host, so
/// the numbers the host works with are the ones the host would have
/// produced -- up to the accumulation order of the dot product.
pub(crate) struct VulkanAttention {
    context: &'static VulkanContext,
    runtime: Option<Box<AttentionRuntime>>,
    /// Set once the device path gave up; the host then owns the
    /// projections.
    disabled: bool,
}

impl VulkanAttention {
    /// Build the adapter when the opt-in asks for it.
    pub(crate) fn for_session(policy: ComputePolicy) -> Option<Self> {
        if policy != ComputePolicy::Auto {
            return None;
        }
        if std::env::var("RMI_QWEN4_VULKAN_ATTN").as_deref() != Ok("1") {
            return None;
        }
        let context = match policy.context() {
            Ok(Some(context)) => context,
            Ok(None) => {
                eprintln!("[Qwen4 Vulkan attention] CPU fallback: no Vulkan device");
                return None;
            }
            Err(error) => {
                eprintln!("[Qwen4 Vulkan attention] CPU fallback: {error}");
                return None;
            }
        };
        Some(Self {
            context,
            runtime: None,
            disabled: false,
        })
    }

    /// Upload the projections and build the device runtime.
    pub(crate) fn init(&mut self, trunk: &HybridTrunk<'_>, rows: usize) -> Result<(), String> {
        if self.disabled {
            return Err("the device attention path is disabled".into());
        }
        if self.runtime.is_some() {
            return Ok(());
        }
        let layers = attention_inputs(trunk);
        let started = std::time::Instant::now();
        let runtime = AttentionRuntime::new(self.context, rows, trunk.config.n_embd, &layers)
            .map_err(|e| e.to_string())?;
        eprintln!(
            "[Qwen4 Vulkan attention] {} layers of projections uploaded in {:.1} s",
            layers.iter().flatten().count(),
            started.elapsed().as_secs_f64(),
        );
        self.runtime = Some(Box::new(runtime));
        Ok(())
    }

    /// Give up the device path; the host owns the projections from here on.
    pub(crate) fn disable(&mut self, reason: &str) {
        if !self.disabled {
            eprintln!("[Qwen4 Vulkan attention] disabled: {reason}");
        }
        self.disabled = true;
        self.runtime = None;
    }

    /// Run one layer's projections on the device.
    pub(crate) fn project(
        &mut self,
        layer: usize,
        rows: usize,
        input: &[f32],
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
    ) -> Result<(), String> {
        if self.disabled {
            return Err("the device attention path is disabled".into());
        }
        // The keep-alive from the last layer ends here, and a new one
        // starts when this layer's projections are read back.
        let keepalive = crate::vulkan::VulkanContext::keepalive_rounds();
        if keepalive > 0 {
            if let Err(error) = self.context.wait_keepalive() {
                eprintln!("[Qwen4 Vulkan keep-alive] disabled: {error}");
            }
        }
        let started = std::time::Instant::now();
        let runtime = self
            .runtime
            .as_mut()
            .ok_or("the device attention runtime is not built")?;
        runtime.write_input(input).map_err(|e| e.to_string())?;
        let mut commands =
            crate::vulkan::ops::TokenCommands::begin(self.context).map_err(|e| e.to_string())?;
        runtime
            .record(&commands, layer, rows)
            .map_err(|e| e.to_string())?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait().map_err(|e| e.to_string())?;
        runtime.read(rows, q, k, v).map_err(|e| e.to_string())?;
        if keepalive > 0 {
            if let Err(error) = self.context.start_keepalive(keepalive) {
                eprintln!("[Qwen4 Vulkan keep-alive] disabled: {error}");
            }
        }
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.attn layer={layer} backend=Vulkan rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }
}

/// The device adapter for the routed experts.
///
/// The experts are the bulk of the model: 256 of them per layer, of which
/// a token uses 8. The table stays on the device and so does the
/// selection, so the host never learns which experts a token picked.
pub(crate) struct VulkanMoe {
    context: &'static VulkanContext,
    runtime: Option<Box<MoeRuntime>>,
    /// Set once the device path gave up; the host then runs the experts.
    disabled: bool,
    /// The tables are uploaded but the host runs the experts.
    ///
    /// This is a diagnostic: it separates the memory the copy takes from
    /// the work the device does.
    upload_only: bool,
}

impl VulkanMoe {
    /// Build the adapter when the opt-in asks for it.
    pub(crate) fn for_session(policy: ComputePolicy) -> Option<Self> {
        if policy != ComputePolicy::Auto {
            return None;
        }
        let mode = std::env::var("RMI_QWEN4_VULKAN_MOE").unwrap_or_default();
        if mode != "1" && mode != "upload" {
            return None;
        }
        let context = match policy.context() {
            Ok(Some(context)) => context,
            Ok(None) => {
                eprintln!("[Qwen4 Vulkan MoE] CPU fallback: no Vulkan device");
                return None;
            }
            Err(error) => {
                eprintln!("[Qwen4 Vulkan MoE] CPU fallback: {error}");
                return None;
            }
        };
        Some(Self {
            context,
            runtime: None,
            disabled: false,
            upload_only: mode == "upload",
        })
    }

    /// Upload the expert tables and build the device runtime.
    ///
    /// The tables are the whole expert set of every layer, which is 35 GB
    /// for Qwen4-35B-A3B. The upload happens once per session.
    pub(crate) fn init(&mut self, trunk: &HybridTrunk<'_>, rows: usize) -> Result<(), String> {
        if self.disabled {
            return Err("the device expert path is disabled".into());
        }
        if self.runtime.is_some() {
            return Ok(());
        }
        let config = &trunk.config;
        let moe_cfg = config
            .moe
            .as_ref()
            .ok_or("missing Qwen4 expert parameters")?;
        let layers = moe_inputs(trunk)?;
        let started = std::time::Instant::now();
        let runtime = MoeRuntime::new(
            self.context,
            rows,
            config.n_embd,
            moe_cfg.n_expert,
            moe_cfg.n_expert_used,
            moe_cfg.n_ff_exp,
            moe_cfg.weights_scale,
            &layers,
        )
        .map_err(|e| e.to_string())?;
        eprintln!(
            "[Qwen4 Vulkan MoE] {} expert tables uploaded in {:.1} s ({:.1} GB)",
            layers.len(),
            started.elapsed().as_secs_f64(),
            runtime.weight_bytes() as f64 / 1e9,
        );
        self.runtime = Some(Box::new(runtime));
        Ok(())
    }

    /// The tables are uploaded but the host runs the experts.
    pub(crate) fn upload_only(&self) -> bool {
        self.upload_only
    }

    /// Give up the device path; the host runs the experts from here on.
    pub(crate) fn disable(&mut self, reason: &str) {
        if !self.disabled {
            eprintln!("[Qwen4 Vulkan MoE] disabled: {reason}");
        }
        self.disabled = true;
        self.runtime = None;
    }

    /// Run one layer's routed experts on the device.
    pub(crate) fn forward(
        &mut self,
        layer: usize,
        rows: usize,
        position: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), String> {
        if self.disabled {
            return Err("the device expert path is disabled".into());
        }
        if self.upload_only {
            return Ok(());
        }
        // The keep-alive from the last layer ends here: the device has
        // been busy while the host computed the rest of that layer, and
        // it has to be free again before this layer's work is queued.
        let keepalive = crate::vulkan::VulkanContext::keepalive_rounds();
        if keepalive > 0 {
            if let Err(error) = self.context.wait_keepalive() {
                eprintln!("[Qwen4 Vulkan keep-alive] disabled: {error}");
            }
        }
        let started = std::time::Instant::now();
        let runtime = self
            .runtime
            .as_mut()
            .ok_or("the device expert runtime is not built")?;
        let write_started = std::time::Instant::now();
        runtime.write_input(input).map_err(|e| e.to_string())?;
        let write_us = write_started.elapsed().as_micros();
        let record_started = std::time::Instant::now();
        let mut commands =
            crate::vulkan::ops::TokenCommands::begin(self.context).map_err(|e| e.to_string())?;
        runtime
            .record_moe(&commands, layer, rows)
            .map_err(|e| e.to_string())?;
        let record_us = record_started.elapsed().as_micros();
        let submit_started = std::time::Instant::now();
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait().map_err(|e| e.to_string())?;
        let submit_us = submit_started.elapsed().as_micros();
        let read_started = std::time::Instant::now();
        runtime.read_output(output).map_err(|e| e.to_string())?;
        let read_us = read_started.elapsed().as_micros();
        // The reduction raises a flag when a routed output is not finite.
        // A NaN that reaches the residual stream is not recoverable, so the
        // device path gives up here and the host takes the experts over.
        if runtime.read_status().map_err(|e| e.to_string())? {
            return Err("the device experts produced a non-finite output".into());
        }
        trace_router(runtime, layer, rows, position, input, output);
        // The device goes back to work while the host computes the rest
        // of the layer: the expert tables are 855 MB a layer, and the
        // wake-up after an idle period costs more than the projections
        // themselves.
        if keepalive > 0 {
            if let Err(error) = self.context.start_keepalive(keepalive) {
                eprintln!("[Qwen4 Vulkan keep-alive] disabled: {error}");
            }
        }
        ComputePolicy::Auto.trace("qwen4.moe", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.moe layer={layer} backend=Vulkan rows={rows} elapsed_us={} \
                 write_us={write_us} record_us={record_us} submit_us={submit_us} read_us={read_us}",
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }
}

/// Write the router's own numbers to the parity trace.
///
/// The host path writes the same checkpoints, so two runs can be joined on
/// `(name, layer, step)`. That is what turns "the text differs" into "the
/// routing differs at layer 3, step 0": the logits, the probabilities, the
/// selected IDs and the normalized weights are the four things that decide
/// which experts a token uses, and each of them can be compared on its own.
fn trace_router(
    runtime: &MoeRuntime,
    layer: usize,
    rows: usize,
    position: usize,
    input: &[f32],
    output: &[f32],
) {
    const NAMES: [&str; 7] = [
        "ffn_moe_input",
        "ffn_moe_logits",
        "ffn_moe_probs",
        "ffn_moe_topk",
        "ffn_moe_weights_norm",
        "ffn_moe_weights_scaled",
        "ffn_moe_out",
    ];
    if !NAMES.iter().any(|name| trace::trace_enabled(name)) {
        return;
    }
    let experts = runtime.expert_count();
    let used = runtime.used_count();
    let width = runtime.width();
    let mut logits = vec![0.0f32; rows * experts];
    let mut probs = vec![0.0f32; rows * experts];
    let mut ids = vec![0u32; rows * used];
    let mut normalized = vec![0.0f32; rows * used];
    let mut scaled = vec![0.0f32; rows * used];
    if runtime
        .read_router(
            rows,
            &mut logits,
            &mut probs,
            &mut ids,
            &mut normalized,
            &mut scaled,
        )
        .is_err()
    {
        return;
    }
    for row in 0..rows {
        let step = position + row;
        trace::layer_1d(
            "ffn_moe_input",
            layer,
            step,
            &input[row * width..(row + 1) * width],
        );
        trace::layer_1d(
            "ffn_moe_logits",
            layer,
            step,
            &logits[row * experts..(row + 1) * experts],
        );
        trace::layer_1d(
            "ffn_moe_probs",
            layer,
            step,
            &probs[row * experts..(row + 1) * experts],
        );
        let slot_ids: Vec<u32> = ids[row * used..(row + 1) * used].to_vec();
        trace::ids("ffn_moe_topk", layer, step, &slot_ids);
        trace::layer_1d(
            "ffn_moe_weights_norm",
            layer,
            step,
            &normalized[row * used..(row + 1) * used],
        );
        trace::layer_1d(
            "ffn_moe_weights_scaled",
            layer,
            step,
            &scaled[row * used..(row + 1) * used],
        );
        trace::layer_1d(
            "ffn_moe_out",
            layer,
            step,
            &output[row * width..(row + 1) * width],
        );
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum OutputKind {
    Vocabulary,
    Mixer,
}

fn select(policy: ComputePolicy, head: bool, hc: bool) -> Option<OutputKind> {
    if policy != ComputePolicy::Auto {
        None
    } else if hc {
        Some(OutputKind::Mixer)
    } else if head {
        Some(OutputKind::Vocabulary)
    } else {
        None
    }
}

pub(crate) enum VulkanOutput {
    Vocabulary(VulkanHead),
    // Lazy upload: a session in which MTP takes over never creates this graph.
    Mixer {
        context: &'static VulkanContext,
        runtime: Option<Box<HcRuntime>>,
        legacy_requested: bool,
    },
}

impl VulkanOutput {
    pub(crate) fn for_session(
        policy: ComputePolicy,
        weight: &Weight<'_>,
        chain: bool,
    ) -> Option<Self> {
        let head = std::env::var("RMI_QWEN4_VULKAN_HEAD").as_deref() == Ok("1");
        let mut hc = std::env::var("RMI_QWEN4_VULKAN_HC").as_deref() == Ok("1");
        if policy == ComputePolicy::Auto
            && hc
            && (crate::ops::kernel::f32_activations() || crate::ops::scalar_mode())
        {
            eprintln!("[Qwen4 Vulkan HC] disabled with RMI_F32_ACTIVATIONS or RMI_SCALAR");
            hc = false;
        }
        // The chain keeps the residual on the device, so the final mixer
        // cannot read the host's copy and the whole head stays on the host.
        // The vocabulary projection does not touch the residual: it is the
        // last big read of a token, and the device does it 2.4x faster.
        let kind = select(policy, head || chain, hc)?;
        let label = if kind == OutputKind::Mixer {
            "HC"
        } else {
            "head"
        };
        let context = match policy.context() {
            Ok(Some(context)) => context,
            Ok(None) => {
                if kind == OutputKind::Mixer {
                    eprintln!("[Qwen4 Vulkan HC] CPU fallback: no Vulkan device");
                }
                return None;
            }
            Err(error) => {
                eprintln!("[Qwen4 Vulkan {label}] CPU fallback: {error}");
                return None;
            }
        };
        if kind == OutputKind::Mixer {
            return Some(Self::Mixer {
                context,
                runtime: None,
                legacy_requested: head,
            });
        }
        match VulkanHead::new(context, weight) {
            Ok(output) => Some(Self::Vocabulary(output)),
            Err(error) => {
                eprintln!("[Qwen4 Vulkan head] CPU fallback: {error}");
                None
            }
        }
    }

    /// Keep the existing MTP route for the remaining lifetime of this session,
    /// including reset. The ordinary HC graph has never been exercised by the verifier.
    pub(crate) fn disable_mixer_for_mtp(output: &mut Option<Self>, weight: &Weight<'_>) {
        if !matches!(output, Some(Self::Mixer { .. })) {
            return;
        }
        let Some(Self::Mixer {
            context,
            legacy_requested,
            ..
        }) = output.take()
        else {
            return;
        };
        eprintln!("[Qwen4 Vulkan HC] disabled for MTP verification");
        if legacy_requested {
            match VulkanHead::new(context, weight) {
                Ok(head) => *output = Some(Self::Vocabulary(head)),
                Err(error) => eprintln!("[Qwen4 Vulkan head] CPU fallback: {error}"),
            }
        }
    }

    /// Project one row with the device's vocabulary head.
    ///
    /// The MTP draft head runs on the host, but its vocabulary projection
    /// does not have to: the device reads the row and writes the logits,
    /// and it is faster than the host's -- 2.7 ms against 6.1 ms for one
    /// row of Qwen4-35B-A3B's 248320 columns.
    ///
    /// Only the vocabulary head qualifies. The mixer head would need the
    /// residual to mix, and asking it for one it cannot have would take
    /// the device head down for the rest of the session.
    pub(crate) fn try_vocabulary_forward(
        output: &mut Option<Self>,
        weight: &Weight<'_>,
        mixed: &[f32],
        logits: &mut [f32],
    ) -> bool {
        let Some(Self::Vocabulary(head)) = output else {
            return false;
        };
        let started = std::time::Instant::now();
        match head.forward(weight, mixed, logits) {
            Ok(()) => {
                ComputePolicy::Auto.trace("qwen4.draft_head", UsedBackend::Vulkan, 1);
                if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                    eprintln!(
                        "qwen4.draft_head elapsed_us={} state=cpu_trunk",
                        started.elapsed().as_micros()
                    );
                }
                true
            }
            Err(error) => {
                eprintln!("[Qwen4 Vulkan head] CPU fallback: {error}");
                *output = None;
                false
            }
        }
    }

    /// Disables a failed graph for the rest of this session. The caller has
    /// already published the full CPU mixed rows; project those on fallback.
    pub(crate) fn try_forward(
        output: &mut Option<Self>,
        weight: &Weight<'_>,
        mixed: &[f32],
        mixer: Option<(&HybridTrunk<'_>, &[f32])>,
        logits: &mut [f32],
    ) -> bool {
        let Some(device) = output else { return false };
        let started = std::time::Instant::now();
        let (scope, label, result) = match device {
            Self::Vocabulary(head) => ("qwen4.output", "head", head.forward(weight, mixed, logits)),
            Self::Mixer {
                context, runtime, ..
            } => {
                let result = (|| {
                    if crate::vulkan::gpu_broken() {
                        return Err("Vulkan disabled after a queue failure".into());
                    }
                    let (trunk, raw) = mixer.ok_or("missing Qwen4 HC residual")?;
                    if runtime.is_none() {
                        let config = &trunk.config;
                        let q4 = config.qwen4.as_ref().ok_or("missing Qwen4 config")?;
                        let head = trunk.qwen4.as_ref().ok_or("missing Qwen4 HC weights")?;
                        *runtime = Some(Box::new(
                            HcRuntime::new(
                                *context,
                                1,
                                q4.hc,
                                config.n_embd,
                                config.norm_eps,
                                &head.hc_head_norm,
                                &head.hc_head_down,
                                &head.hc_head_up,
                                weight,
                            )
                            .map_err(|e| e.to_string())?,
                        ));
                    }
                    runtime
                        .as_mut()
                        .unwrap()
                        .forward(raw, logits)
                        .map_err(|e| e.to_string())
                })();
                ("qwen4.output_hc", "HC", result)
            }
        };
        match result {
            Ok(()) => {
                ComputePolicy::Auto.trace(scope, UsedBackend::Vulkan, 1);
                if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                    eprintln!(
                        "{scope} elapsed_us={} state=cpu_trunk",
                        started.elapsed().as_micros()
                    );
                }
                true
            }
            Err(error) => {
                eprintln!("[Qwen4 Vulkan {label}] CPU fallback: {error}");
                *output = None;
                false
            }
        }
    }
}

pub(crate) struct VulkanHead {
    runtime: BatchedLinearRuntime,
    spec: GpuMatmulSpec,
    layout: crate::vulkan::ops::GpuWeightLayout,
}

impl VulkanHead {
    fn new(
        context: &'static crate::vulkan::VulkanContext,
        weight: &Weight<'_>,
    ) -> Result<Self, String> {
        let spec = GpuMatmulSpec::prepared(weight).map_err(|e| e.to_string())?;
        match spec.format {
            GpuWeightFormat::Q6_K => context.validate_q8_k_activation_contract()?,
            GpuWeightFormat::Q8_0 => context.validate_q8_0_activation_contract()?,
            other => return Err(format!("unvalidated output projection format {other:?}")),
        }
        // The vocabulary projection is the last big read of a token, and it
        // has as many output rows as the model has words: the transposed
        // layout reads them 2.4x faster and keeps the reduction order, so
        // the logits are the same.
        let layout = crate::vulkan::ops::dense_projection_layout(
            context,
            spec.format,
            weight.n_in,
            weight.n_out,
        );
        let runtime = BatchedLinearRuntime::new(context, 1, weight.n_in, weight.n_out, 2)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            runtime,
            spec,
            layout,
        })
    }

    fn forward(
        &mut self,
        weight: &Weight<'_>,
        hidden: &[f32],
        logits: &mut [f32],
    ) -> Result<(), String> {
        if crate::vulkan::gpu_broken() {
            return Err("Vulkan disabled after a queue failure".into());
        }
        if hidden.len() != weight.n_in
            || logits.len() != weight.n_out
            || hidden.iter().any(|v| !v.is_finite())
        {
            return Err("invalid hidden row or output shape".into());
        }
        let bytes = weight
            .kernel
            .weight_bytes()
            .ok_or("output has no packed weight bytes")?;
        self.runtime
            .matmul_rows_in_layout(
                bytes,
                self.spec,
                hidden,
                1,
                weight.n_in,
                weight.n_out,
                logits,
                None,
                self.layout,
            )
            .map_err(|e| e.to_string())?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("device returned non-finite logits".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::GGMLType;
    use crate::ops::kernel::QuantizedTensor;

    #[test]
    fn output_opt_ins_preserve_default_and_strict_policy() {
        assert_eq!(select(ComputePolicy::Auto, false, false), None);
        assert_eq!(select(ComputePolicy::Cpu, true, true), None);
        assert_eq!(select(ComputePolicy::Vulkan, true, true), None);
        assert_eq!(
            select(ComputePolicy::Auto, true, false),
            Some(OutputKind::Vocabulary)
        );
        assert_eq!(
            select(ComputePolicy::Auto, false, true),
            Some(OutputKind::Mixer)
        );
        assert_eq!(
            select(ComputePolicy::Auto, true, true),
            Some(OutputKind::Mixer)
        );
    }

    #[test]
    #[ignore = "requires a real Vulkan compute device"]
    fn mixed_head_reuses_resident_weights_and_discards_failed_projection() {
        let context = ComputePolicy::Auto
            .context()
            .unwrap()
            .expect("hardware Vulkan device");
        let n_in = 256;
        let n_out = 8;
        // A valid Q8_0 block: 32 signed values and an f16 scale. Make
        // every row/block distinct and exercise resident reuse on 3 inputs.
        let mut bytes = vec![0u8; n_out * (n_in / 32) * 34];
        for (i, block) in bytes.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&0x3400u16.to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = (((i * 13 + j * 17) % 113) as i8 - 56) as u8;
            }
        }
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q8_0,
            n_in,
            n_out,
        ));
        let mut head = Some(VulkanOutput::Vocabulary(
            VulkanHead::new(context, &weight).unwrap(),
        ));
        let mut logits = vec![0.0; n_out];
        let mut observed = Vec::new();
        for step in 0..3 {
            let input = (0..n_in)
                .map(|i| ((i + step) as f32 * 0.173).sin())
                .collect::<Vec<_>>();
            let expected = {
                let _cpu = ComputePolicy::Cpu.cpu_scope();
                weight.matmul(&input)
            };
            assert!(VulkanOutput::try_forward(
                &mut head,
                &weight,
                &input,
                None,
                &mut logits
            ));
            let upper = expected
                .iter()
                .fold(0f64, |sum, &value| sum + f64::from(value).powi(2));
            let error = expected.iter().zip(&logits).fold(0f64, |sum, (&a, &b)| {
                sum + (f64::from(a) - f64::from(b)).powi(2)
            });
            assert!((error / upper).sqrt() < 3e-3, "{expected:?} vs {logits:?}");
            observed.push(logits.clone());
        }
        assert_ne!(observed[0], observed[1]);
        let before = context.submission_count();
        let Some(VulkanOutput::Vocabulary(device)) = &mut head else {
            panic!("expected the vocabulary-only runtime")
        };
        device.runtime.begin_commands = |_| Err(crate::vulkan::VulkanError::Timeout);
        let previous = logits.clone();
        assert!(!VulkanOutput::try_forward(
            &mut head,
            &weight,
            &[0.0; 256],
            None,
            &mut logits
        ));
        assert_eq!(context.submission_count(), before);
        assert_eq!(logits, previous);
        assert!(head.is_none());
        assert!(!VulkanOutput::try_forward(
            &mut head,
            &weight,
            &[0.0; 256],
            None,
            &mut logits
        ));
    }
}
