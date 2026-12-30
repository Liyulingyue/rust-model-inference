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
use crate::vulkan::ops::ArenaRegion;
use crate::vulkan::ops::Qwen3Ops;
use crate::vulkan::ops::{
    qwen4_attn::AttentionRuntime, qwen4_gdn::GdnRuntime, qwen4_hc::HcLayerRuntime,
    qwen4_moe::MoeRuntime, TokenCommands,
};
use crate::vulkan::GpuBuffer;
use crate::vulkan::VulkanContext;
use crate::vulkan::VulkanError;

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

/// Hand a region from one runtime to another.
///
/// The four runtimes share one arena when the opt-in asks for it, and then
/// the two regions are the same bytes: the copy is not needed, and it is
/// not cheap either -- it is two barriers and a transfer, and the barrier
/// before it flushes the cache the next kernel reads.
fn hand_off(
    commands: &TokenCommands<'_>,
    source: &Qwen3Ops<'_>,
    source_region: ArenaRegion,
    target: &Qwen3Ops<'_>,
    target_region: ArenaRegion,
) -> Result<(), String> {
    if source.arena().buffer == target.arena().buffer
        && source_region.offset == target_region.offset
    {
        return Ok(());
    }
    commands
        .copy_region(source, source_region, target, target_region)
        .map_err(|e| e.to_string())
}

/// Whether the chain's four runtimes share one arena.
///
/// With one arena the hand-off between the mixer, the recurrent layer and
/// the experts is a region and not a copy: the mixer writes the mixed row
/// where the recurrent layer reads it, and the block region is where the
/// recurrent layer and the experts write their output. A copy is two
/// barriers and a transfer each, and the barrier before a copy flushes the
/// cache the next kernel reads, so a layer paid for four of them.
///
/// `RMI_QWEN4_VULKAN_SHARED_ARENA=0` turns the shared arena off, and the
/// four runtimes go back to one arena each.
pub(crate) fn shared_arena_enabled() -> bool {
    !matches!(
        std::env::var("RMI_QWEN4_VULKAN_SHARED_ARENA").as_deref(),
        Ok("0")
    )
}

/// Whether the device scales the shared expert's term itself.
///
/// The device can reproduce the host's scale: the repository transcribes
/// glibc's `expf` in `glibc_expf.glsl`, and the gate's dot follows the
/// host's left-to-right order. The exponential needs a device with
/// `shaderFloat64`, so a device without it keeps the scale on the host.
///
/// `RMI_QWEN4_VULKAN_SHARED_SCALE=device` asks for the device's scale;
/// the default leaves the scale on the host.
pub(crate) fn shared_scale_on_device() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("RMI_QWEN4_VULKAN_SHARED_SCALE").as_deref(),
            Ok("device")
        )
    })
}

/// What a recorded submission is for.
///
/// The chain records a submission before the layer that uses it runs, and
/// the layer that uses it says which part it expects: a whole recurrent
/// layer, the head of a dense layer or its tail.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PendingKind {
    /// A whole recurrent layer: one submission.
    Merged,
    /// The head of a layer: the part before the host's attention.
    Head,
    /// The tail of a layer: the part after the host's attention.
    Tail,
}

/// A submission whose commands are recorded but not yet submitted.
struct PendingLayer {
    commands: TokenCommands<'static>,
    kind: PendingKind,
    /// The segment the commands cover: the first layer and how many.
    ///
    /// A segment is a run of recurrent layers in one command buffer. The
    /// host asks for the first layer of the run and the device does the
    /// rest of it, so the host has to know which layers the submission
    /// already covered.
    segment: Option<(usize, usize)>,
}

/// Whether the chain records the next submission ahead of its use.
///
/// `RMI_QWEN4_VULKAN_PRE=0` turns it off, which is what the A/B against
/// the chain without the two command buffers uses.
fn pre_record_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RMI_QWEN4_VULKAN_PRE").as_deref() != Ok("0"))
}

/// Whether a recurrent layer is merged into one submission.
///
/// `RMI_QWEN4_VULKAN_CHAIN_MERGE=0` keeps the two submissions apart.
pub(crate) fn chain_merge_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("RMI_QWEN4_VULKAN_CHAIN_MERGE").as_deref(),
            Ok("0")
        )
    })
}

/// Whether a run of recurrent layers shares one submission.
///
/// `RMI_QWEN4_VULKAN_CHAIN_SEGMENT=0` keeps one layer per submission.
fn segment_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("RMI_QWEN4_VULKAN_CHAIN_SEGMENT").as_deref(),
            Ok("0")
        )
    })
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
    /// The segment the last submission covered: the first layer and how many.
    ///
    /// The layers inside it ran with the first one, so the host has nothing
    /// to do for them.
    done_segment: Option<(usize, usize)>,
    /// Whether the next recording goes into the second command buffer.
    ///
    /// The two alternate: the buffer that was just submitted is still in
    /// flight, and it must not be recorded into again until the device is
    /// done with it.
    next_secondary: bool,
    /// The layer the PLE layer comes before, when the model has one.
    ///
    /// The PLE layer reads and writes the residual on the host, so the
    /// block that is pending has to be folded on the device before it.
    ple_layer: Option<usize>,
    /// Set once the device path gave up; the host then owns everything.
    disabled: bool,
    /// The arena the four runtimes share, when they share one.
    ///
    /// The field comes last on purpose: the runtimes are dropped before it,
    /// and the buffer they recorded into must outlive them.
    shared_arena: Option<GpuBuffer>,
    /// A copy of the recurrent state, for a rejected draft.
    ///
    /// The state advances in place, so a draft that the target rejects has
    /// to put it back. The copy is the device's own: the state is 67 MB a
    /// token, and the host's memcpy of it would cost more than the layer
    /// that produced it. It is allocated when the first draft asks for it,
    /// so the greedy path never pays for it.
    state_shadow: Option<GpuBuffer>,
}

impl Drop for Qwen4DeviceChain {
    fn drop(&mut self) {
        // The runtimes borrow the shared arena, so they go first.
        self.layers = None;
        self.attention = None;
        self.moe = None;
        self.gdn = None;
        if let Some(shadow) = self.state_shadow.take() {
            unsafe { self.context.destroy_buffer(&shadow) };
        }
        if let Some(arena) = self.shared_arena.take() {
            unsafe { self.context.destroy_buffer(&arena) };
        }
    }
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
            done_segment: None,
            next_secondary: false,
            ple_layer: None,
            disabled: false,
            shared_arena: None,
            state_shadow: None,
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
        // The PLE layer comes before the layer of the same index, and it
        // folds the pending block on the device before it reads the
        // residual back.
        self.ple_layer = q4.ple_layer;
        let moe_cfg = config
            .moe
            .as_ref()
            .ok_or("missing Qwen4 expert parameters")?;

        let mixers = crate::vulkan::qwen4::hc_mixer_inputs(trunk)?;
        let started = std::time::Instant::now();
        let attention_inputs = crate::vulkan::qwen4::attention_inputs(trunk);
        let moe_inputs = crate::vulkan::qwen4::moe_inputs(trunk)?;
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

        // The four runtimes share one arena when the opt-in asks for it.
        // The hand-off between them is then a region and not a copy: the
        // mixer's mixed row is the recurrent layer's input and the experts'
        // input, and the block region is the output of both. A copy is not
        // only the bytes: it is two barriers, and the barrier before the
        // copy flushes the cache the next kernel reads.
        let (layers, attention, mut moe, gdn, shared_arena) = if shared_arena_enabled() {
            // The plans are pure, so the chain lays the four runtimes out
            // in one arena before any of them is built.
            let hc_plan = HcLayerRuntime::plan(
                self.context,
                0,
                rows,
                q4.hc,
                config.n_embd,
                config.norm_eps,
                &mixers,
            )
            .map_err(|e| e.to_string())?;
            let gdn_plan =
                GdnRuntime::plan(self.context, hc_plan.size(), rows, gdn_shape, &gdn_inputs)
                    .map_err(|e| e.to_string())?;
            let moe_plan = MoeRuntime::plan(
                self.context,
                gdn_plan.size(),
                rows,
                config.n_embd,
                moe_cfg.n_expert,
                moe_cfg.n_expert_used,
                moe_cfg.n_ff_exp,
                moe_cfg.weights_scale,
                &moe_inputs,
            )
            .map_err(|e| e.to_string())?;
            let attn_plan = AttentionRuntime::plan(
                self.context,
                moe_plan.size(),
                rows,
                config.n_embd,
                &attention_inputs,
            )
            .map_err(|e| e.to_string())?;
            let total = attn_plan.size();
            let (arena, _staging) = unsafe {
                self.context
                    .allocate_operator_arena(total, false)
                    .map_err(|e| e.to_string())?
            };
            // A runtime that fails to build leaves the buffer behind: the
            // chain owns it now, and the chain is the only thing that may
            // destroy it.
            let built: Result<_, VulkanError> = (|| {
                let layers = HcLayerRuntime::build(
                    self.context,
                    hc_plan,
                    rows,
                    q4.hc,
                    config.n_embd,
                    config.norm_eps,
                    &mixers,
                    Some(arena),
                )?;
                let gdn = GdnRuntime::build(
                    self.context,
                    gdn_plan,
                    rows,
                    gdn_shape,
                    &gdn_inputs,
                    Some(arena),
                )?;
                let moe = MoeRuntime::build(
                    self.context,
                    moe_plan,
                    rows,
                    config.n_embd,
                    moe_cfg.n_expert,
                    moe_cfg.n_expert_used,
                    moe_cfg.n_ff_exp,
                    moe_cfg.weights_scale,
                    &moe_inputs,
                    Some(arena),
                )?;
                let attention = AttentionRuntime::build(
                    self.context,
                    attn_plan,
                    rows,
                    config.n_embd,
                    &attention_inputs,
                    Some(arena),
                )?;
                Ok((layers, attention, moe, gdn))
            })();
            let (layers, mut attention, mut moe, mut gdn) = match built {
                Ok(built) => built,
                Err(error) => {
                    unsafe { self.context.destroy_buffer(&arena) };
                    return Err(error.to_string());
                }
            };
            // The hand-off regions are the same bytes now. The mixed row
            // and the block are one row of the residual each, so the
            // regions they name have to be the same size.
            let mixed = layers.mixed_region();
            let block = layers.block_region();
            if mixed.size != gdn.input().size
                || mixed.size != moe.input().size
                || mixed.size != attention.input().size
                || block.size != gdn.output().size
                || block.size != moe.output().size
            {
                unsafe { self.context.destroy_buffer(&arena) };
                return Err("the shared arena's hand-off regions disagree".into());
            }
            gdn.set_input(mixed);
            gdn.set_output(block);
            moe.set_input(mixed);
            moe.set_output(block);
            attention.set_input(mixed);
            (layers, attention, moe, gdn, Some(arena))
        } else {
            let layers = HcLayerRuntime::new(
                self.context,
                rows,
                q4.hc,
                config.n_embd,
                config.norm_eps,
                &mixers,
            )
            .map_err(|e| e.to_string())?;
            let attention =
                AttentionRuntime::new(self.context, rows, config.n_embd, &attention_inputs)
                    .map_err(|e| e.to_string())?;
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
            let gdn = GdnRuntime::new(self.context, rows, gdn_shape, &gdn_inputs)
                .map_err(|e| e.to_string())?;
            (layers, attention, moe, gdn, None)
        };
        // The device's scale needs a device with `shaderFloat64`: the
        // exponential is glibc's `expf`, transcribed in double precision.
        moe.set_shared_scale_on_device(
            shared_expert_on_device()
                && shared_scale_on_device()
                && self.context.supports_shader_float64(),
        );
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
        self.shared_arena = shared_arena;
        Ok(())
    }

    /// Copy the recurrent state into the shadow.
    ///
    /// A draft that the target rejects leaves the recurrent state advanced
    /// over rows that were never committed, and the state cannot be
    /// truncated the way the KV cache can. The shadow is the copy the
    /// rollback puts back.
    pub(crate) fn shadow_recurrent_state(&mut self) -> Result<(), String> {
        let gdn = self
            .gdn
            .as_ref()
            .ok_or("the recurrent runtime is not built")?;
        let bytes = gdn.state_bytes();
        if self.state_shadow.is_none() {
            let shadow =
                unsafe { self.context.alloc_device_static(bytes) }.map_err(|e| e.to_string())?;
            self.state_shadow = Some(shadow);
        }
        let shadow = self
            .state_shadow
            .as_ref()
            .ok_or("the recurrent state shadow went away")?;
        let mut commands = TokenCommands::begin(self.context).map_err(|e| e.to_string())?;
        gdn.shadow_state(shadow, &commands)
            .map_err(|e| e.to_string())?;
        commands.submit_and_wait().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Put the recurrent state back from the shadow.
    ///
    /// The caller restores the shadow the draft took before it ran, so the
    /// state is where the committed rows leave it. The rows that were
    /// committed on top of it have to be replayed over the recurrent layers
    /// afterwards; the state update consumes nothing but the layers'
    /// projections.
    pub(crate) fn restore_recurrent_state(&mut self) -> Result<(), String> {
        let gdn = self
            .gdn
            .as_ref()
            .ok_or("the recurrent runtime is not built")?;
        let shadow = self
            .state_shadow
            .as_ref()
            .ok_or("there is no recurrent state shadow to restore")?;
        let mut commands = TokenCommands::begin(self.context).map_err(|e| e.to_string())?;
        gdn.restore_state(shadow, &commands)
            .map_err(|e| e.to_string())?;
        commands.submit_and_wait().map_err(|e| e.to_string())?;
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
    ///
    /// When the device owns the scale there is no host work in a layer at
    /// all, so a run of recurrent layers shares one submission: the device
    /// does them back to back and the host waits once. The layers inside
    /// the run come back here as well, and they have nothing left to do.
    pub(crate) fn layer_merged(
        &mut self,
        rows: usize,
        layer: usize,
        block: &[f32],
    ) -> Result<(), String> {
        // A layer inside a run that the device already did with the first
        // one: the host has nothing to add to it.
        if let Some((first, count)) = self.done_segment {
            if layer >= first && layer < first + count {
                return Ok(());
            }
        }
        let started = std::time::Instant::now();
        let pre = pre_record_enabled();
        // The commands for this run were recorded while the device ran the
        // previous one. The first layer of a run has no previous one, so it
        // is recorded here.
        let (mut commands, segment) = match self.pending.take() {
            Some(pending) if pending.kind == PendingKind::Merged => {
                let segment = pending
                    .segment
                    .ok_or("the recorded submission has no segment")?;
                (pending.commands, segment)
            }
            Some(_) => return Err("the recorded submission is not a whole layer".into()),
            None => {
                let count = self.segment_len(layer);
                (self.record_segment(rows, layer, count)?, (layer, count))
            }
        };
        if !block.is_empty() && !self.chained_on_device() {
            // The arena is mapped, so this is a host copy into device memory.
            // With the scale on the device the device copied the block
            // itself, so the host's copy would only overwrite it with the
            // same bytes.
            let layers = self
                .layers
                .as_ref()
                .ok_or("the device chain is not built")?;
            layers
                .arena()
                .write_f32(layers.block_region(), block)
                .map_err(|e| e.to_string())?;
        }
        // Submit, and record the next run while the device runs this one.
        commands.submit_nowait().map_err(|e| e.to_string())?;
        if pre {
            if let Some(next) = self.next_layer(segment.0 + segment.1 - 1) {
                let (next_commands, kind, next_segment) = self.record_next(rows, next)?;
                self.pending = Some(PendingLayer {
                    commands: next_commands,
                    kind,
                    segment: next_segment,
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
        self.done_segment = Some(segment);
        ComputePolicy::Auto.trace("qwen4.chain", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.chain merged layer={layer} layers={} backend=Vulkan rows={rows} elapsed_us={}",
                segment.1,
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }

    /// Whether several recurrent layers share one submission.
    ///
    /// The host has to have nothing to do in the layers between them: with
    /// the host's scale the host reads the shared term back, scales it and
    /// adds it to the routed output, and that is host work per layer. With
    /// the device's scale the term is already in the routed output, the
    /// device carries the block to the next layer, and the host reads
    /// nothing at all.
    ///
    /// `RMI_QWEN4_VULKAN_CHAIN_SEGMENT=0` keeps one layer per submission,
    /// which is the A/B against the run.
    fn segments_enabled(&self) -> bool {
        chain_merge_enabled() && self.chained_on_device() && segment_enabled()
    }

    /// The layers one submission covers, starting at `layer`.
    ///
    /// A run ends at a dense layer, because the host's sparse attention
    /// sits between its head and its tail, and at the PLE layer, because
    /// that one reads the residual on the host. The PLE layer's own layer
    /// is on the far side of the host's work, so a run may start at it.
    fn segment_len(&self, layer: usize) -> usize {
        if !self.segments_enabled() {
            return 1;
        }
        let mut count = 1;
        let mut next = layer + 1;
        while next < self.recurrent.len() {
            if self.recurrent[next].is_none() {
                break;
            }
            if self.ple_layer == Some(next) {
                break;
            }
            count += 1;
            next += 1;
        }
        count
    }

    /// Whether the device carries the block from one layer to the next.
    ///
    /// The host's scale is the host's business: it reads the shared term
    /// back, scales it and adds it to the routed output, and the next
    /// layer's block is that row. With the scale on the device the routed
    /// output already carries the shared term, so the device can copy it
    /// to the block region itself -- and the host has nothing to read.
    fn chained_on_device(&self) -> bool {
        self.moe
            .as_ref()
            .map(|moe| moe.shared_scale_on_device())
            .unwrap_or(false)
    }

    /// The layer after this one, when there is one and it can be recorded
    /// ahead of its turn.
    ///
    /// The PLE layer comes before the layer of the same index and folds the
    /// pending block on the device, so a layer recorded across it would
    /// fold that block before the PLE layer has it. The PLE layer's own
    /// layer is therefore recorded where it is used.
    fn next_layer(&self, layer: usize) -> Option<usize> {
        let next = layer + 1;
        if next >= self.recurrent.len() {
            return None;
        }
        if self.ple_layer == Some(next) {
            return None;
        }
        Some(next)
    }

    /// Record the first submission of a layer.
    ///
    /// A recurrent layer is one submission when the chain merges it, and a
    /// dense layer starts with its head. A run of recurrent layers is one
    /// submission when the device owns the scale.
    fn record_next(
        &mut self,
        rows: usize,
        layer: usize,
    ) -> Result<(TokenCommands<'static>, PendingKind, Option<(usize, usize)>), String> {
        let recurrent = self.recurrent.get(layer).copied().flatten();
        match recurrent {
            Some(_) if chain_merge_enabled() => {
                let count = self.segment_len(layer);
                Ok((
                    self.record_segment(rows, layer, count)?,
                    PendingKind::Merged,
                    Some((layer, count)),
                ))
            }
            _ => Ok((self.record_head(rows, layer)?, PendingKind::Head, None)),
        }
    }

    /// Begin the command buffer the next recording goes into.
    ///
    /// The two buffers alternate: the one that was submitted is still in
    /// flight, and it must not be recorded into again.
    fn begin_next(
        context: &'static VulkanContext,
        next_secondary: &mut bool,
    ) -> Result<TokenCommands<'static>, String> {
        let commands = if *next_secondary {
            TokenCommands::begin_secondary(context).map_err(|e| e.to_string())?
        } else {
            TokenCommands::begin(context).map_err(|e| e.to_string())?
        };
        *next_secondary = !*next_secondary;
        Ok(commands)
    }

    /// Record the device work of a run of recurrent layers.
    ///
    /// One command buffer covers the whole run: each layer folds the
    /// previous one's block into the residual, mixes its own input, runs
    /// the recurrent layer and the experts, and leaves the block for the
    /// next one. The regions the layers share are reused in order, and the
    /// copies between them are what order the layers.
    fn record_segment(
        &mut self,
        rows: usize,
        first: usize,
        count: usize,
    ) -> Result<TokenCommands<'static>, String> {
        // The device carries the block on its own when the scale is on the
        // device; see `chained_on_device`.
        let chained = self.chained_on_device();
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
        let mut commands = Self::begin_next(context, next_secondary)?;
        record_recurrent_run(
            &commands,
            layers,
            gdn,
            moe,
            recurrent,
            pending_combine,
            chained,
            rows,
            first,
            count,
        )?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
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
        let pre = pre_record_enabled();
        // The head was recorded while the device ran the previous layer.
        let mut commands = match self.pending.take() {
            Some(pending) if pending.kind == PendingKind::Head => pending.commands,
            Some(_) => return Err("the recorded submission is not a layer head".into()),
            None => self.record_head(rows, layer)?,
        };
        if !block.is_empty() && !self.chained_on_device() {
            // The arena is mapped, so this is a host copy into device memory.
            // With the scale on the device the device copied the block
            // itself, so the host's copy would only overwrite it with the
            // same bytes.
            let layers = self
                .layers
                .as_ref()
                .ok_or("the device chain is not built")?;
            layers
                .arena()
                .write_f32(layers.block_region(), block)
                .map_err(|e| e.to_string())?;
        }
        // Submit, and record the tail while the device runs the head.
        commands.submit_nowait().map_err(|e| e.to_string())?;
        if pre {
            let recurrent = self.recurrent.get(layer).copied().flatten().is_some();
            let (tail, segment) = self.record_tail(rows, layer, recurrent)?;
            self.pending = Some(PendingLayer {
                commands: tail,
                kind: PendingKind::Tail,
                segment,
            });
        }
        commands.wait().map_err(|e| e.to_string())?;
        ComputePolicy::Auto.trace("qwen4.chain", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.chain head layer={layer} backend=Vulkan rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }

    /// Record the head of a layer.
    ///
    /// The head folds the pending block output into the residual, mixes the
    /// attention block input and projects Q/K/V -- or, for a recurrent
    /// layer, hands the row to the recurrent layer and runs it.
    fn record_head(&mut self, rows: usize, layer: usize) -> Result<TokenCommands<'static>, String> {
        let Self {
            context,
            layers,
            attention,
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
        let recurrent_index = recurrent.get(layer).copied().flatten();
        let mut commands = Self::begin_next(context, next_secondary)?;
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
                // The projections read their input from their own region:
                // hand the mixed row over on the device.
                hand_off(
                    &commands,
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
                hand_off(
                    &commands,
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
        // The host reads what this submission writes.
        commands.host_reads_arena();
        Ok(commands)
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
        let pre = pre_record_enabled();
        // The tail was recorded while the device ran the head.
        let (mut commands, segment) = match self.pending.take() {
            Some(pending) if pending.kind == PendingKind::Tail => {
                (pending.commands, pending.segment)
            }
            Some(_) => return Err("the recorded submission is not a layer tail".into()),
            None => self.record_tail(rows, layer, attn_out.is_none())?,
        };
        if let Some(block) = attn_out {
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
            // A run of recurrent layers that the tail carries counts as
            // submitted with it: the host has nothing to do for its layers.
            let after = match segment {
                Some((first, count)) => first + count - 1,
                None => layer,
            };
            if let Some(next) = self.next_layer(after) {
                let (next_commands, kind, next_segment) = self.record_next(rows, next)?;
                self.pending = Some(PendingLayer {
                    commands: next_commands,
                    kind,
                    segment: next_segment,
                });
            }
        }
        commands.wait().map_err(|e| e.to_string())?;
        // The reduction raises a flag when a routed output is not finite.
        if self
            .moe
            .as_ref()
            .ok_or("the expert runtime is not built")?
            .read_status()
            .map_err(|e| e.to_string())?
        {
            return Err("the device experts produced a non-finite output".into());
        }
        if let Some(segment) = segment {
            self.done_segment = Some(segment);
        }
        ComputePolicy::Auto.trace("qwen4.chain", UsedBackend::Vulkan, rows);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "qwen4.chain tail layer={layer} backend=Vulkan rows={rows} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(())
    }

    /// Record the tail of a layer.
    ///
    /// Folds the block output into the residual, mixes the expert block
    /// input, hands that row to the experts and runs them.
    ///
    /// `recurrent_copy` says the block output is on the device already: a
    /// recurrent layer without the merge copies it over, and that copy has
    /// to be recorded before the fold that reads it.
    fn record_tail(
        &mut self,
        rows: usize,
        layer: usize,
        recurrent_copy: bool,
    ) -> Result<(TokenCommands<'static>, Option<(usize, usize)>), String> {
        // The device carries the block on its own when the scale is on the
        // device; see `chained_on_device`.
        let chained = self.chained_on_device();
        // The tail can carry the next run of recurrent layers: nothing of the
        // host's sits between a dense layer's experts and the run after it.
        let next = layer + 1;
        let next_run = if chained && segment_enabled() && self.ple_layer != Some(next) {
            match self.recurrent.get(next).copied().flatten() {
                Some(_) => Some((next, self.segment_len(next))),
                None => None,
            }
        } else {
            None
        };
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
        let mut commands = Self::begin_next(context, next_secondary)?;
        if recurrent_copy {
            // The recurrent layer's output is on the device already.
            let gdn = gdn.as_ref().ok_or("the recurrent runtime is not built")?;
            hand_off(
                &commands,
                gdn.arena(),
                gdn.output(),
                layers.arena(),
                layers.block_region(),
            )
            .map_err(|e| e.to_string())?;
        }
        layers
            .record_combine(&commands, rows)
            .map_err(|e| e.to_string())?;
        layers
            .record_mix(&commands, rows, layer * 2 + 1)
            .map_err(|e| e.to_string())?;
        // The experts read their input from their own region: hand the mixed
        // row over on the device.
        let moe = moe.as_ref().ok_or("the expert runtime is not built")?;
        hand_off(
            &commands,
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
        // The device carries the block on its own: see `record_merged`.
        if chained {
            hand_off(
                &commands,
                moe.arena(),
                moe.output(),
                layers.arena(),
                layers.block_region(),
            )
            .map_err(|e| e.to_string())?;
        }
        *pending_combine = Some(layer);
        if let Some((first, count)) = next_run {
            let gdn = gdn.as_ref().ok_or("the recurrent runtime is not built")?;
            record_recurrent_run(
                &commands,
                layers,
                gdn,
                moe,
                recurrent,
                pending_combine,
                chained,
                rows,
                first,
                count,
            )?;
        }
        // The host reads what this submission writes.
        commands.host_reads_arena();
        Ok((commands, next_run))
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
        // With the scale on the device the device copied the block itself;
        // see `chained_on_device`.
        let chained = self.chained_on_device();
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
        let mut commands = TokenCommands::begin(context).map_err(|e| e.to_string())?;
        if !chained {
            // With the scale on the device the device copied the block
            // itself; see `chained_on_device`.
            layers
                .arena()
                .write_f32(layers.block_region(), block)
                .map_err(|e| e.to_string())?;
        }
        layers
            .record_combine(&commands, rows)
            .map_err(|e| e.to_string())?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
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

    /// Whether the device scales the shared expert's term itself.
    ///
    /// The host then has nothing to add: the routed output it reads back
    /// already carries the scaled shared term.
    pub(crate) fn shared_scale_on_device(&self) -> bool {
        self.moe
            .as_ref()
            .map(|moe| moe.shared_scale_on_device())
            .unwrap_or(false)
    }

    /// The device's shared expert term, before the host scales it.
    pub(crate) fn read_shared_term(&mut self, rows: usize) -> Result<Vec<f32>, String> {
        let Some(moe) = self.moe.as_mut() else {
            return Err("the device chain is not built".into());
        };
        moe.shared_term_read(rows).map_err(|e| e.to_string())
    }
}

/// Record a run of recurrent layers into a command buffer.
///
/// Each layer folds the previous one's block into the residual, mixes its
/// own input, runs the recurrent layer and the experts, and leaves the
/// block for the next one. `pending_combine` carries the fold between the
/// layers and is set to the run's last layer.
#[allow(clippy::too_many_arguments)]
fn record_recurrent_run(
    commands: &TokenCommands<'_>,
    layers: &HcLayerRuntime,
    gdn: &GdnRuntime,
    moe: &MoeRuntime,
    recurrent: &[Option<usize>],
    pending_combine: &mut Option<usize>,
    chained: bool,
    rows: usize,
    first: usize,
    count: usize,
) -> Result<(), String> {
    for layer in first..first + count {
        let Some(index) = recurrent.get(layer).copied().flatten() else {
            return Err("the layer is not recurrent".into());
        };
        // The fold uses the injection weights the previous mix wrote, so it
        // has to come before this layer's mix overwrites them.
        if *pending_combine == Some(layer.wrapping_sub(1)) {
            layers
                .record_combine(commands, rows)
                .map_err(|e| e.to_string())?;
            commands.mark("chain.combine");
            *pending_combine = None;
        }
        layers
            .record_mix(commands, rows, layer * 2)
            .map_err(|e| e.to_string())?;
        commands.mark("chain.mix1");
        hand_off(
            &commands,
            layers.arena(),
            layers.mixed_region(),
            gdn.arena(),
            gdn.input(),
        )
        .map_err(|e| e.to_string())?;
        commands.mark("chain.copy1");
        gdn.record(commands, index, rows, true)
            .map_err(|e| e.to_string())?;
        // The recurrent layer's output is already on the device: hand it to
        // the mixer that folds it back into the residual.
        hand_off(
            &commands,
            gdn.arena(),
            gdn.output(),
            layers.arena(),
            layers.block_region(),
        )
        .map_err(|e| e.to_string())?;
        commands.mark("chain.copy2");
        layers
            .record_combine(commands, rows)
            .map_err(|e| e.to_string())?;
        commands.mark("chain.combine2");
        layers
            .record_mix(commands, rows, layer * 2 + 1)
            .map_err(|e| e.to_string())?;
        commands.mark("chain.mix2");
        hand_off(
            &commands,
            layers.arena(),
            layers.mixed_region(),
            moe.arena(),
            moe.input(),
        )
        .map_err(|e| e.to_string())?;
        commands.mark("chain.copy3");
        moe.record_moe(commands, layer, rows)
            .map_err(|e| e.to_string())?;
        commands.mark("chain.experts");
        if shared_expert_on_device() {
            moe.record_shared_expert(commands, layer, rows)
                .map_err(|e| e.to_string())?;
            commands.mark("chain.shared");
        }
        // The device carries the block on its own: the routed output, with
        // the shared term already in it, goes to the block region, and the
        // next layer's fold reads it from there. The host then does not have
        // to read the output back and write it again -- and it does not have
        // to read anything at all, which is what lets several layers share
        // one submission.
        if chained {
            hand_off(
                &commands,
                moe.arena(),
                moe.output(),
                layers.arena(),
                layers.block_region(),
            )
            .map_err(|e| e.to_string())?;
        }
        *pending_combine = Some(layer);
    }
    Ok(())
}
