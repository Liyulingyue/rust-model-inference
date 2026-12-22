//! Qwen4's device chain: one submission for the device work of a layer.
//!
//! The segment opt-ins ([`crate::vulkan::qwen4`]) each own a runtime, each
//! own an arena, and each submit on their own: a layer costs three to five
//! submissions, and every submission ends in a fence. On this machine the
//! fence and the wake-up behind it cost about as much as the work itself
//! -- the device reads 26.7 MB of expert weights in 0.11 ms but the
//! submission around it takes 0.43 ms -- so the granularity, not the kernel,
//! is what decides whether the device is worth using.
//!
//! This chain puts the hyper-connection mixers, the attention projections
//! and the routed experts of a layer into one command buffer. The three
//! runtimes keep their own arenas; the hand-off between them is a buffer
//! copy recorded in the same command buffer, so the data never travels
//! through the host and the submission boundary stays where the host
//! genuinely needs the values:
//!
//! ```text
//! layer head: fold the previous block -> mix the attention input ->
//!             hand the row to the projections -> project Q/K/V
//!             (the host reads Q/K/V and does the sparse attention)
//! layer tail: fold the attention output -> mix the expert input ->
//!             hand the row to the experts -> run the experts
//!             (the host reads the routed output and adds the shared expert)
//! ```
//!
//! The host still owns the sparse attention, the shared expert and the PLE
//! layer, so a layer is two submissions instead of five. The path is
//! opt-in (`RMI_QWEN4_VULKAN_CHAIN=1`, `--compute auto`) and the default is
//! still the CPU path.

use crate::compute::{ComputePolicy, UsedBackend};
use crate::models::qwen35::trunk::HybridTrunk;
use crate::vulkan::ops::{
    qwen4_attn::AttentionRuntime, qwen4_gdn::GdnRuntime, qwen4_hc::HcLayerRuntime,
    qwen4_moe::MoeRuntime, TokenCommands,
};
use crate::vulkan::VulkanContext;

/// Whether the shared expert runs on the device.
///
/// The device path is **off by default**: it is slower end to end on
/// this model, and the reason is worth writing down. The shared term
/// itself is cheap on the device (100 us a layer against the host's
/// 438 us), but the device's reduction order is not the host's, so the
/// model's last bits move. That moves the MoE's routing -- the device
/// reads the selected experts from scattered tables, and a different
/// selection is a different scatter -- and it moves the sparse
/// attention's block selection. Measured on Qwen4-35B-A3B (32 greedy
/// tokens): the decode goes from 2.63 s with the host's shared expert
/// to 3.16 s with the device's, 20% slower, even though 17.5 ms a
/// token of host work moved onto the device.
///
/// `RMI_QWEN4_VULKAN_SHARED=1` turns it on; the device's shared expert
/// is the enabler for "two recurrent layers in one submission", so it
/// stays in the tree while the routing sensitivity is understood.
pub(crate) fn shared_expert_on_device() -> bool {
    matches!(std::env::var("RMI_QWEN4_VULKAN_SHARED").as_deref(), Ok("1"))
}

/// A layer whose commands are recorded but not yet submitted.
struct PendingLayer {
    commands: TokenCommands<'static>,
}

/// The device chain of one Qwen4 session.
pub(crate) struct Qwen4DeviceChain {
    context: &'static VulkanContext,
    layers: Option<Box<HcLayerRuntime>>,
    attention: Option<Box<AttentionRuntime>>,
    moe: Option<Box<MoeRuntime>>,
    /// The recurrent layers, with their state on the device.
    gdn: Option<Box<GdnRuntime>>,
    /// The recurrent index of every layer that has one.
    recurrent: Vec<Option<usize>>,
    /// The layer whose block output is still to be folded into the residual.
    ///
    /// The fold is recorded with the next layer's head, so the chain holds
    /// the block output until then.
    pending_combine: Option<usize>,
    /// The commands of a layer that was recorded but not submitted.
    ///
    /// The chain records the next layer while the device runs the current
    /// one: recording a layer is the host's work, and the device has its
    /// own to do meanwhile. The submission then follows the host's work
    /// for the previous layer.
    pending: Option<PendingLayer>,
    /// Whether the next recording goes into the second command buffer.
    ///
    /// The two alternate: the buffer that was just submitted is still in
    /// flight, and it must not be recorded into again until the device is
    /// done with it.
    next_secondary: bool,
    /// Set once the device path gave up; the host then owns everything.
    disabled: bool,
}

impl Qwen4DeviceChain {
    /// Build the chain when the opt-in asks for it.
    pub(crate) fn for_session(policy: ComputePolicy) -> Option<Self> {
        if policy != ComputePolicy::Auto {
            return None;
        }
        if std::env::var("RMI_QWEN4_VULKAN_CHAIN").as_deref() != Ok("1") {
            return None;
        }
        let context = match policy.context() {
            Ok(Some(context)) => context,
            Ok(None) => {
                eprintln!("[Qwen4 Vulkan chain] CPU fallback: no Vulkan device");
                return None;
            }
            Err(error) => {
                eprintln!("[Qwen4 Vulkan chain] CPU fallback: {error}");
                return None;
            }
        };
        Some(Self {
            context,
            layers: None,
            attention: None,
            moe: None,
            gdn: None,
            recurrent: Vec::new(),
            pending_combine: None,
            pending: None,
            next_secondary: false,
            disabled: false,
        })
    }

    /// Upload the weights and build the device runtimes.
    pub(crate) fn init(&mut self, trunk: &HybridTrunk<'_>, rows: usize) -> Result<(), String> {
        if self.disabled {
            return Err("the device chain is disabled".into());
        }
        if self.layers.is_some() {
            return Ok(());
        }
        let config = &trunk.config;
        let q4 = config.qwen4.as_ref().ok_or("missing Qwen4 config")?;
        let moe_cfg = config
            .moe
            .as_ref()
            .ok_or("missing Qwen4 expert parameters")?;

        let mixers = crate::vulkan::qwen4::hc_mixer_inputs(trunk)?;
        let started = std::time::Instant::now();
        let layers = HcLayerRuntime::new(
            self.context,
            rows,
            q4.hc,
            config.n_embd,
            config.norm_eps,
            &mixers,
        )
        .map_err(|e| e.to_string())?;

        let attention_inputs = crate::vulkan::qwen4::attention_inputs(trunk);
        let attention = AttentionRuntime::new(self.context, rows, config.n_embd, &attention_inputs)
            .map_err(|e| e.to_string())?;

        let moe_inputs = crate::vulkan::qwen4::moe_inputs(trunk)?;
        let moe = MoeRuntime::new(
            self.context,
            rows,
            config.n_embd,
            moe_cfg.n_expert,
            moe_cfg.n_expert_used,
            moe_cfg.n_ff_exp,
            moe_cfg.weights_scale,
            &moe_inputs,
        )
        .map_err(|e| e.to_string())?;

        // The recurrent layers keep their state on the device: the state is
        // 85 MB a token, so moving it back and forth would cost more than
        // the layer itself.
        let mut recurrent = vec![None; trunk.layers.len()];
        let mut recurrent_count = 0usize;
        for (index, is_recurrent) in config.is_recurrent.iter().enumerate() {
            if *is_recurrent {
                recurrent[index] = Some(recurrent_count);
                recurrent_count += 1;
            }
        }
        let (gdn_shape, gdn_inputs) = crate::vulkan::qwen4::gdn_inputs(trunk)?;
        let gdn = GdnRuntime::new(self.context, rows, gdn_shape, &gdn_inputs)
            .map_err(|e| e.to_string())?;
        gdn.zero_state().map_err(|e| e.to_string())?;

        eprintln!(
            "[Qwen4 Vulkan chain] {} mixers, {} projections, {} expert tables and {} recurrent \
             layers uploaded in {:.1} s ({:.1} GB)",
            mixers.len(),
            attention_inputs.iter().flatten().count(),
            moe_inputs.len(),
            gdn_inputs.len(),
            started.elapsed().as_secs_f64(),
            moe.weight_bytes() as f64 / 1e9,
        );
        self.layers = Some(Box::new(layers));
        self.attention = Some(Box::new(attention));
        self.moe = Some(Box::new(moe));
        self.gdn = Some(Box::new(gdn));
        self.recurrent = recurrent;
        Ok(())
    }

    /// Give up the device path; the host owns everything from here on.
    pub(crate) fn disable(&mut self, reason: &str) {
        if !self.disabled {
            eprintln!("[Qwen4 Vulkan chain] disabled: {reason}");
        }
        self.disabled = true;
        self.layers = None;
        self.attention = None;
        self.moe = None;
    }

    /// Seed the device residual with the token embedding.
    pub(crate) fn init_res(&mut self, rows: usize, embedding: &[f32]) -> Result<(), String> {
        self.layers
            .as_mut()
            .ok_or("the device chain is not built")?
            .init_res(rows, embedding)
            .map_err(|e| e.to_string())
    }

    /// Read the device residual back for the paths that need it on the host.
    pub(crate) fn read_res(&mut self, rows: usize) -> Result<Vec<f32>, String> {
        self.layers
            .as_mut()
            .ok_or("the device chain is not built")?
            .read_res(rows)
            .map_err(|e| e.to_string())
    }

    /// Write the host residual back after the host changed it.
    pub(crate) fn write_res(&mut self, rows: usize, residual: &[f32]) -> Result<(), String> {
        self.layers
            .as_mut()
            .ok_or("the device chain is not built")?
            .write_res(rows, residual)
            .map_err(|e| e.to_string())
    }

    /// One recurrent layer in a single submission.
    ///
    /// A recurrent layer has no host work between its head and its tail:
    /// the mixers, the recurrent layer and the experts all run on the
    /// device, and the block output stays there. So the whole layer fits in
    /// one command buffer, and the submission overhead is paid once instead
    /// of twice.
    pub(crate) fn layer_merged(
        &mut self,
        rows: usize,
        layer: usize,
        block: &[f32],
    ) -> Result<(), String> {
        let started = std::time::Instant::now();
        // The recording of the next layer is off with `RMI_QWEN4_VULKAN_PRE=0`:
        // the chain then records a layer where it is used, the way it did
        // before the two command buffers existed.
        let pre = std::env::var("RMI_QWEN4_VULKAN_PRE").as_deref() != Ok("0");
        // The commands for this layer were recorded while the device ran
        // the previous one. The first layer of a run has no previous one,
        // so it is recorded here.
        let mut commands = match self.pending.take() {
            Some(pending) => pending.commands,
            None => self.record_merged(rows, layer)?,
        };
        if !block.is_empty() {
            // The arena is mapped, so this is a host copy into device memory.
            let layers = self
                .layers
                .as_ref()
                .ok_or("the device chain is not built")?;
            layers
                .arena()
                .write_f32(layers.block_region(), block)
                .map_err(|e| e.to_string())?;
        }
        // Submit, and record the next layer while the device runs this one.
        commands.submit_nowait().map_err(|e| e.to_string())?;
        if pre {
            if let Some(next) = self.next_recurrent_layer(layer) {
                let next_commands = self.record_merged(rows, next)?;
                self.pending = Some(PendingLayer {
                    commands: next_commands,
                });
            }
        }
        commands.wait().map_err(|e| e.to_string())?;
        if self
            .moe
            .as_ref()
            .ok_or("the expert runtime is not built")?
            .read_status()
            .map_err(|e| e.to_string())?
        {
            return Err("the device experts produced a non-finite output".into());
        }
        ComputePolicy::Auto.trace("qwen4.chain", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.chain merged layer={layer} backend=Vulkan rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }

    /// The layer after this one, when it is recurrent too.
    ///
    /// Only a recurrent layer is recorded ahead of its submission: a dense
    /// layer has the host's sparse attention between its head and its
    /// tail, and its head is recorded where it is used.
    fn next_recurrent_layer(&self, layer: usize) -> Option<usize> {
        let next = layer + 1;
        self.recurrent.get(next).copied().flatten()?;
        Some(next)
    }

    /// Record one recurrent layer's device work.
    fn record_merged(
        &mut self,
        rows: usize,
        layer: usize,
    ) -> Result<TokenCommands<'static>, String> {
        let Self {
            context,
            layers,
            moe,
            gdn,
            recurrent,
            pending_combine,
            next_secondary,
            ..
        } = self;
        let context: &'static VulkanContext = *context;
        let Some(layers) = layers.as_mut() else {
            return Err("the device chain is not built".into());
        };
        let Some(gdn) = gdn.as_ref() else {
            return Err("the recurrent runtime is not built".into());
        };
        let Some(moe) = moe.as_ref() else {
            return Err("the expert runtime is not built".into());
        };
        let Some(index) = recurrent.get(layer).copied().flatten() else {
            return Err("the layer is not recurrent".into());
        };
        // The two command buffers alternate: the one that was submitted is
        // still in flight, and it must not be recorded into again.
        let commands = if *next_secondary {
            TokenCommands::begin_secondary(context).map_err(|e| e.to_string())?
        } else {
            TokenCommands::begin(context).map_err(|e| e.to_string())?
        };
        *next_secondary = !*next_secondary;
        // The fold uses the injection weights the previous mix wrote, so it
        // has to come before this layer's mix overwrites them.
        if *pending_combine == Some(layer.wrapping_sub(1)) {
            layers
                .record_combine(&commands, rows)
                .map_err(|e| e.to_string())?;
            commands.mark("chain.combine");
            *pending_combine = None;
        }
        layers
            .record_mix(&commands, rows, layer * 2)
            .map_err(|e| e.to_string())?;
        commands.mark("chain.mix1");
        commands
            .copy_region(
                layers.arena(),
                layers.mixed_region(),
                gdn.arena(),
                gdn.input(),
            )
            .map_err(|e| e.to_string())?;
        commands.mark("chain.copy1");
        gdn.record(&commands, index, rows, true)
            .map_err(|e| e.to_string())?;
        // The recurrent layer's output is already on the device: hand it to
        // the mixer that folds it back into the residual.
        commands
            .copy_region(
                gdn.arena(),
                gdn.output(),
                layers.arena(),
                layers.block_region(),
            )
            .map_err(|e| e.to_string())?;
        commands.mark("chain.copy2");
        layers
            .record_combine(&commands, rows)
            .map_err(|e| e.to_string())?;
        commands.mark("chain.combine2");
        layers
            .record_mix(&commands, rows, layer * 2 + 1)
            .map_err(|e| e.to_string())?;
        commands.mark("chain.mix2");
        commands
            .copy_region(
                layers.arena(),
                layers.mixed_region(),
                moe.arena(),
                moe.input(),
            )
            .map_err(|e| e.to_string())?;
        commands.mark("chain.copy3");
        moe.record_moe(&commands, layer, rows)
            .map_err(|e| e.to_string())?;
        commands.mark("chain.experts");
        if shared_expert_on_device() {
            moe.record_shared_expert(&commands, layer, rows)
                .map_err(|e| e.to_string())?;
            commands.mark("chain.shared");
        }
        *pending_combine = Some(layer);
        Ok(commands)
    }

    /// The head of a layer.
    ///
    /// Folds the pending block output into the residual, mixes the attention
    /// block input, hands that row to the projections and projects Q/K/V --
    /// or, for a recurrent layer, hands the row to the recurrent layer and
    /// runs it. One submission covers all of it.
    pub(crate) fn layer_head(
        &mut self,
        rows: usize,
        layer: usize,
        block: &[f32],
    ) -> Result<(), String> {
        let started = std::time::Instant::now();
        let Self {
            context,
            layers,
            attention,
            gdn,
            recurrent,
            pending_combine,
            ..
        } = self;
        let Some(layers) = layers.as_mut() else {
            return Err("the device chain is not built".into());
        };
        let recurrent_index = recurrent.get(layer).copied().flatten();
        let commands = TokenCommands::begin(context).map_err(|e| e.to_string())?;
        // The arena is mapped, so this is a host copy into device memory.
        if !block.is_empty() {
            layers
                .arena()
                .write_f32(layers.block_region(), block)
                .map_err(|e| e.to_string())?;
        }
        // The fold uses the injection weights the previous mix wrote, so it
        // has to come before this layer's mix overwrites them.
        if *pending_combine == Some(layer.wrapping_sub(1)) {
            layers
                .record_combine(&commands, rows)
                .map_err(|e| e.to_string())?;
            *pending_combine = None;
        }
        layers
            .record_mix(&commands, rows, layer * 2)
            .map_err(|e| e.to_string())?;
        match recurrent_index {
            Some(index) => {
                let gdn = gdn.as_ref().ok_or("the recurrent runtime is not built")?;
                // The projections read their input from their own arena: hand
                // the mixed row over on the device.
                commands
                    .copy_region(
                        layers.arena(),
                        layers.mixed_region(),
                        gdn.arena(),
                        gdn.input(),
                    )
                    .map_err(|e| e.to_string())?;
                gdn.record(&commands, index, rows, true)
                    .map_err(|e| e.to_string())?;
            }
            None => {
                let attention = attention
                    .as_ref()
                    .ok_or("the attention runtime is not built")?;
                commands
                    .copy_region(
                        layers.arena(),
                        layers.mixed_region(),
                        attention.arena(),
                        attention.input(),
                    )
                    .map_err(|e| e.to_string())?;
                attention
                    .record(&commands, layer, rows)
                    .map_err(|e| e.to_string())?;
            }
        }
        commands.submit_and_wait().map_err(|e| e.to_string())?;
        ComputePolicy::Auto.trace("qwen4.chain", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.chain head layer={layer} backend=Vulkan rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }

    /// The tail of a layer.
    ///
    /// Folds the block output into the residual, mixes the expert block
    /// input, hands that row to the experts and runs them. One submission
    /// covers all of it.
    ///
    /// `attn_out` is the host's attention output; a recurrent layer has
    /// none, because its output is already on the device.
    pub(crate) fn layer_tail(
        &mut self,
        rows: usize,
        layer: usize,
        attn_out: Option<&[f32]>,
    ) -> Result<(), String> {
        let started = std::time::Instant::now();
        let Self {
            context,
            layers,
            moe,
            gdn,
            recurrent,
            pending_combine,
            ..
        } = self;
        let Some(layers) = layers.as_mut() else {
            return Err("the device chain is not built".into());
        };
        let recurrent_index = recurrent.get(layer).copied().flatten();
        let commands = TokenCommands::begin(context).map_err(|e| e.to_string())?;
        match attn_out {
            Some(block) => {
                // The arena is mapped, so this is a host copy into device memory.
                layers
                    .arena()
                    .write_f32(layers.block_region(), block)
                    .map_err(|e| e.to_string())?;
            }
            None => {
                // The recurrent layer's output is on the device already.
                let gdn = gdn.as_ref().ok_or("the recurrent runtime is not built")?;
                commands
                    .copy_region(
                        gdn.arena(),
                        gdn.output(),
                        layers.arena(),
                        layers.block_region(),
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
        layers
            .record_combine(&commands, rows)
            .map_err(|e| e.to_string())?;
        layers
            .record_mix(&commands, rows, layer * 2 + 1)
            .map_err(|e| e.to_string())?;
        // The experts read their input from their own arena: hand the mixed
        // row over on the device.
        let moe = moe.as_ref().ok_or("the expert runtime is not built")?;
        commands
            .copy_region(
                layers.arena(),
                layers.mixed_region(),
                moe.arena(),
                moe.input(),
            )
            .map_err(|e| e.to_string())?;
        moe.record_moe(&commands, layer, rows)
            .map_err(|e| e.to_string())?;
        if shared_expert_on_device() {
            moe.record_shared_expert(&commands, layer, rows)
                .map_err(|e| e.to_string())?;
        }
        commands.submit_and_wait().map_err(|e| e.to_string())?;
        // The reduction raises a flag when a routed output is not finite.
        if moe.read_status().map_err(|e| e.to_string())? {
            return Err("the device experts produced a non-finite output".into());
        }
        *pending_combine = Some(layer);
        let _ = recurrent_index;
        ComputePolicy::Auto.trace("qwen4.chain", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.chain tail layer={layer} backend=Vulkan rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }

    /// Fold the pending block output into the residual on its own.
    ///
    /// The PLE layer reads and writes the residual on the host, so the fold
    /// that precedes it cannot wait for the next layer's head.
    pub(crate) fn flush_pending(&mut self, rows: usize, block: &[f32]) -> Result<(), String> {
        // A layer that was recorded ahead of its turn belongs to the state
        // before this flush: the fold it recorded is the one this flush
        // does, and the PLE layer rewrites the residual on the host after
        // it. So the early recording is dropped and the layer is recorded
        // again where it is used.
        self.pending = None;
        let Self {
            context,
            layers,
            pending_combine,
            ..
        } = self;
        if pending_combine.is_none() {
            return Ok(());
        }
        let Some(layers) = layers.as_mut() else {
            return Err("the device chain is not built".into());
        };
        let commands = TokenCommands::begin(context).map_err(|e| e.to_string())?;
        layers
            .arena()
            .write_f32(layers.block_region(), block)
            .map_err(|e| e.to_string())?;
        layers
            .record_combine(&commands, rows)
            .map_err(|e| e.to_string())?;
        commands.submit_and_wait().map_err(|e| e.to_string())?;
        *pending_combine = None;
        ComputePolicy::Auto.trace("qwen4.chain", UsedBackend::Vulkan, rows);
        Ok(())
    }

    /// The mixed block input the host reads for the sparse attention.
    pub(crate) fn read_mixed(&mut self, rows: usize) -> Result<Vec<f32>, String> {
        let Some(layers) = self.layers.as_mut() else {
            return Err("the device chain is not built".into());
        };
        let hidden = rows * layers.width();
        layers
            .arena()
            .read_f32(layers.mixed_region(), hidden)
            .map(|values| values.to_vec())
            .map_err(|e| e.to_string())
    }

    /// The projected queries, keys and values the host reads.
    pub(crate) fn read_qkv(
        &mut self,
        rows: usize,
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
    ) -> Result<(), String> {
        let Some(attention) = self.attention.as_mut() else {
            return Err("the device chain is not built".into());
        };
        attention.read(rows, q, k, v).map_err(|e| e.to_string())
    }

    /// The routed output of the layer the host reads.
    pub(crate) fn read_moe(&mut self, rows: usize, output: &mut [f32]) -> Result<(), String> {
        let Some(moe) = self.moe.as_mut() else {
            return Err("the device chain is not built".into());
        };
        moe.read_output(&mut output[..rows * moe.width()])
            .map_err(|e| e.to_string())
    }
}
