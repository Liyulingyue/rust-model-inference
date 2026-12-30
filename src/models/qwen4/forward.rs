//! Qwen4 forward pass on top of the shared Qwen3.5 hybrid trunk.
//!
//! Qwen4 keeps the Qwen3.5 gated-delta-net layers and MoE FFN, but replaces
//! every layer norm with four hyper-connection residual streams and injects
//! PLE n-gram embeddings on one linear-attention layer. The attention layers
//! are the shared dense gated-attention implementation; the recurrent layers
//! are the shared GDN implementation with a sigmoid output gate instead of
//! the Qwen3.5 silu gate.
//!
//! QSA keeps every causal cell while the completed pools fit its budget;
//! otherwise the shared attention reads only the selected full pools and tail.

use crate::core::scratchpad::KvCache;
use crate::core::thread_pool::ComputePool;
use crate::models::qwen35::trunk::config::{Qwen35Moe, Qwen4Params};
use crate::models::qwen35::trunk::moe::forward_qwen35moe_token;
use crate::models::qwen35::trunk::scratch::Qwen35Scratchpad;
use crate::models::qwen35::trunk::weights::{HybridTrunk, Qwen35MoeWeights};
use crate::ops::kernel::Weight;
use crate::ops::{rms_norm_inplace, silu_inplace};

/// The row capacity of the in-layer device runtime: the largest chunk the
/// device path accepts. A bigger chunk keeps the residual on the host.
#[cfg(feature = "vulkan")]
const DEVICE_MAX_ROWS: usize = 256;

/// The time each stage of a layer took, in microseconds.
///
/// The device path moves the hyper-connection to the device, so the time
/// of the host and the device have to be told apart before the split can
/// be read as a cost.
#[derive(Clone, Copy, Default)]
struct StageTimings {
    attention_us: u64,
    moe_us: u64,
    mix_us: u64,
    combine_us: u64,
    head_us: u64,
    device_us: u64,
}

thread_local! {
    static STAGE_TIMINGS: std::cell::RefCell<StageTimings> =
        std::cell::RefCell::new(StageTimings::default());
    /// The draft block runs on the host and must not land in the trunk's
    /// account.
    static STAGE_SUSPENDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// True when the stage timings are collected.
fn stage_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RMI_QWEN4_STAGE_TRACE").is_some())
}

/// Suspends the stage account until the guard is dropped.
///
/// The draft block runs on the host outside the trunk, so its time must
/// not land in the trunk's account.
struct StageSuspend;

impl StageSuspend {
    fn new() -> Self {
        STAGE_SUSPENDED.with(|suspended| suspended.set(true));
        Self
    }
}

impl Drop for StageSuspend {
    fn drop(&mut self) {
        STAGE_SUSPENDED.with(|suspended| suspended.set(false));
    }
}

/// Add the time a stage took to the account.
fn add_stage_time(slot: fn(&mut StageTimings) -> &mut u64, started: std::time::Instant) {
    if !stage_trace_enabled() {
        return;
    }
    if STAGE_SUSPENDED.with(|suspended| suspended.get()) {
        return;
    }
    let elapsed = started.elapsed().as_micros() as u64;
    STAGE_TIMINGS.with(|timings| {
        let mut timings = timings.borrow_mut();
        *slot(&mut timings) += elapsed;
    });
}

/// Report the stage split of one forward and start a new account.
fn report_stage_timings(forward_started: std::time::Instant) {
    // The submission trace is the device's own account of the forward: how
    // many submissions it took and how long each part of one took.
    #[cfg(feature = "vulkan")]
    crate::vulkan::dump_submit_trace();
    if !stage_trace_enabled() {
        return;
    }
    let timings = STAGE_TIMINGS.with(|timings| {
        let mut timings = timings.borrow_mut();
        let taken = *timings;
        *timings = StageTimings::default();
        taken
    });
    let total = timings.attention_us
        + timings.moe_us
        + timings.mix_us
        + timings.combine_us
        + timings.head_us;
    if total == 0 {
        return;
    }
    // The wall time of the forward is the reference: the stages that are
    // not on the list are the residual traffic, the norms and the sampler.
    let wall_us = forward_started.elapsed().as_micros() as u64;
    eprintln!(
        "[qwen4 stage] attention={:.3} ms ({:.0}%), moe={:.3} ms ({:.0}%), \
         hc_mix={:.3} ms ({:.0}%), hc_combine={:.3} ms ({:.0}%), head={:.3} ms ({:.0}%), \
         device={:.3} ms, other={:.3} ms, wall={:.3} ms",
        timings.attention_us as f64 / 1000.0,
        timings.attention_us as f64 * 100.0 / total as f64,
        timings.moe_us as f64 / 1000.0,
        timings.moe_us as f64 * 100.0 / total as f64,
        timings.mix_us as f64 / 1000.0,
        timings.mix_us as f64 * 100.0 / total as f64,
        timings.combine_us as f64 / 1000.0,
        timings.combine_us as f64 * 100.0 / total as f64,
        timings.head_us as f64 / 1000.0,
        timings.head_us as f64 * 100.0 / total as f64,
        timings.device_us as f64 / 1000.0,
        wall_us.saturating_sub(total) as f64 / 1000.0,
        wall_us as f64 / 1000.0,
    );
}

/// Report the residual streams of a layer, for the paths that compare them.
///
/// The device path keeps the residual on the device, so the host copy is
/// only the one the PLE layer and the final mixer work on.
#[cfg(feature = "parity-trace")]
fn trace_residual(
    name: &str,
    il: usize,
    n_tokens: usize,
    hc: usize,
    n_embd: usize,
    scratch: &Qwen35Scratchpad,
) {
    if !crate::parity_trace::enabled(name) {
        return;
    }
    let qs = scratch.qwen4.as_ref().unwrap();
    let width = hc * n_embd;
    crate::parity_trace::report(crate::parity_trace::checkpoint_rows(
        name,
        Some(il),
        &[n_tokens, width],
        &qs.hc_res[..n_tokens * width],
    ));
}

/// A diagnostic knob that perturbs the block input by a rounding-level
/// amount.
///
/// The device mix and the host mix do not agree bit for bit: the device
/// runs a quantized GEMV and the host a float one, so the block input
/// differs by about one ulp. This knob reproduces that difference on the
/// host alone, which separates "the device path computes something else"
/// from "the model is sensitive at the quantization boundary".
fn perturb_block_input(mixed: Vec<f32>) -> Vec<f32> {
    static EPSILON: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let epsilon = *EPSILON.get_or_init(|| {
        std::env::var("RMI_QWEN4_HC_PERTURB")
            .ok()
            .and_then(|value| value.parse::<f32>().ok())
            .filter(|value| value.is_finite())
            .unwrap_or(0.0)
    });
    if epsilon == 0.0 {
        return mixed;
    }
    mixed
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let phase = ((index % 23) as f32) / 23.0 - 0.5;
            value * (1.0 + epsilon * phase)
        })
        .collect()
}

/// Copy a device residual into the host scratch, keeping its capacity.
#[cfg(feature = "vulkan")]
fn copy_residual(scratch: &mut Qwen35Scratchpad, residual: &[f32]) {
    let qs = scratch.qwen4.as_mut().unwrap();
    let len = residual.len().min(qs.hc_res.len());
    qs.hc_res[..len].copy_from_slice(&residual[..len]);
}

/// The in-layer device adapter, when the opt-in asks for it.
///
/// `Ok(None)` means the device path is off and the host owns the residual.
#[cfg(feature = "vulkan")]
fn device_layers(scratch: &Qwen35Scratchpad) -> bool {
    scratch
        .qwen4
        .as_ref()
        .and_then(|q| q.vulkan_layers.as_ref())
        .is_some()
}

/// Mix the residual into a block input on the device.
#[cfg(feature = "vulkan")]
fn device_mix(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    mixer: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(layers) = scratch
        .qwen4
        .as_mut()
        .and_then(|q| q.vulkan_layers.as_mut())
    else {
        return Ok(None);
    };
    Ok(Some(layers.mix(rows, mixer)?))
}

/// Fold a block output into the device residual.
#[cfg(feature = "vulkan")]
fn device_combine(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    block: &[f32],
) -> Result<bool, String> {
    let Some(layers) = scratch
        .qwen4
        .as_mut()
        .and_then(|q| q.vulkan_layers.as_mut())
    else {
        return Ok(false);
    };
    layers.combine(rows, block)?;
    Ok(true)
}

/// Fold a block output into the device residual and mix the next block input.
#[cfg(feature = "vulkan")]
fn device_combine_and_mix(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    block: &[f32],
    mixer: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(layers) = scratch
        .qwen4
        .as_mut()
        .and_then(|q| q.vulkan_layers.as_mut())
    else {
        return Ok(None);
    };
    Ok(Some(layers.combine_and_mix(rows, block, mixer)?))
}

/// Run one layer's routed experts on the device.
///
/// `Ok(false)` means the device path is off and the host owns the experts.
///
/// The device owns the routed experts only. The shared expert is a dense
/// projection of the same width as the block input, and the host adds it
/// here with the same code the host path uses, so the shared term is the
/// same number in both paths.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn device_moe(
    scratch: &mut Qwen35Scratchpad,
    layer: usize,
    rows: usize,
    position: usize,
    width: usize,
    input: &[f32],
    moe: &Qwen35MoeWeights<'_>,
    moe_cfg: &Qwen35Moe,
    pool: &ComputePool,
) -> Result<bool, String> {
    let Some(qwen4) = scratch.qwen4.as_mut() else {
        return Ok(false);
    };
    let Some(vulkan_moe) = qwen4.vulkan_moe.as_mut() else {
        return Ok(false);
    };
    if vulkan_moe.upload_only() {
        return Ok(false);
    }
    let mut output = vec![0.0f32; rows * width];
    vulkan_moe.forward(layer, rows, position, input, &mut output)?;
    scratch.buf[..rows * width].copy_from_slice(&output);
    // The shared expert, one token at a time: the host path does the same
    // per token, and the block output is the routed term plus this.
    for token in 0..rows {
        let row = &input[token * width..(token + 1) * width];
        let target = &mut scratch.buf[token * width..(token + 1) * width];
        let gate = crate::models::qwen35::trunk::moe::shared_expert_gate(
            moe,
            row,
            &mut scratch.prepared,
            pool,
        )?;
        crate::models::qwen35::trunk::moe::add_shared_expert(
            moe,
            moe_cfg,
            row,
            target,
            &mut scratch.prepared,
            pool,
            gate,
            layer,
            position + token,
        )?;
    }
    Ok(true)
}

/// Read the device residual back for the paths that need it on the host.
#[cfg(feature = "vulkan")]
fn device_read_res(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(layers) = scratch
        .qwen4
        .as_mut()
        .and_then(|q| q.vulkan_layers.as_mut())
    else {
        return Ok(None);
    };
    Ok(Some(layers.read_res(rows)?))
}

/// Write the host residual back after the host changed it.
#[cfg(feature = "vulkan")]
fn device_write_res(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    residual: &[f32],
) -> Result<bool, String> {
    let Some(layers) = scratch
        .qwen4
        .as_mut()
        .and_then(|q| q.vulkan_layers.as_mut())
    else {
        return Ok(false);
    };
    layers.write_res(rows, residual)?;
    Ok(true)
}

/// The device path owns the residual for the whole layer stack, so the
/// host copy is only kept for the paths that need it there.
#[cfg(feature = "vulkan")]
fn device_seed(
    scratch: &mut Qwen35Scratchpad,
    trunk: &HybridTrunk<'_>,
    rows: usize,
    embedding: &[f32],
) -> Result<(), String> {
    let Some(layers) = scratch
        .qwen4
        .as_mut()
        .and_then(|q| q.vulkan_layers.as_mut())
    else {
        return Ok(());
    };
    layers.init(trunk, DEVICE_MAX_ROWS)?;
    layers.init_res(rows, embedding)?;
    Ok(())
}

/// Build the device expert runtime, when the opt-in asks for it.
#[cfg(feature = "vulkan")]
fn device_moe_init(scratch: &mut Qwen35Scratchpad, trunk: &HybridTrunk<'_>) -> Result<(), String> {
    let Some(moe) = scratch.qwen4.as_mut().and_then(|q| q.vulkan_moe.as_mut()) else {
        return Ok(());
    };
    moe.init(trunk, DEVICE_MAX_ROWS)
}

/// Build the device attention runtime, when the opt-in asks for it.
#[cfg(feature = "vulkan")]
fn device_attn_init(scratch: &mut Qwen35Scratchpad, trunk: &HybridTrunk<'_>) -> Result<(), String> {
    let Some(attention) = scratch.qwen4.as_mut().and_then(|q| q.vulkan_attn.as_mut()) else {
        return Ok(());
    };
    attention.init(trunk, DEVICE_MAX_ROWS)
}

/// The device chain, when the opt-in asks for it.
#[cfg(feature = "vulkan")]
fn device_chain(scratch: &Qwen35Scratchpad) -> bool {
    scratch
        .qwen4
        .as_ref()
        .and_then(|q| q.vulkan_chain.as_ref())
        .is_some()
}

/// Whether the block that runs next stays on the host.
///
/// The MTP head is a block of its own, and the chain knows only the
/// trunk's layers, so the head runs on the host.
#[cfg(feature = "vulkan")]
fn device_draft_on_host(scratch: &Qwen35Scratchpad) -> bool {
    scratch.qwen4.as_ref().is_some_and(|q| q.draft_on_host)
}

/// Build the device runtimes and seed the device residual.
#[cfg(feature = "vulkan")]
fn device_chain_seed(
    scratch: &mut Qwen35Scratchpad,
    trunk: &HybridTrunk<'_>,
    rows: usize,
    embedding: &[f32],
) -> Result<(), String> {
    let Some(qwen4) = scratch.qwen4.as_mut() else {
        return Ok(());
    };
    let Some(chain) = qwen4.vulkan_chain.as_mut() else {
        return Ok(());
    };
    chain.init(trunk, DEVICE_MAX_ROWS)?;
    chain.init_res(rows, embedding)?;
    Ok(())
}

/// Whether the chain merges a recurrent layer into one submission.
///
/// A recurrent layer has no host work between its head and its tail, so
/// the whole layer fits in one command buffer. On by default; set the
/// variable to 0 to keep the two submissions apart.
#[cfg(feature = "vulkan")]
fn device_chain_merge(scratch: &Qwen35Scratchpad) -> bool {
    // The chain reads the same switch: it has to know whether a recurrent
    // layer is one submission or two before it records the next one.
    if !crate::vulkan::qwen4_chain::chain_merge_enabled() {
        return false;
    }
    device_chain(scratch)
}

/// Keeps the pool's workers awake for as long as it lives.
///
/// The device chain leaves the host with nothing to do between the layers,
/// so the pool's workers would park and the sparse attention would pay for
/// waking them. The guard puts them back to parking when the run is over,
/// whichever way it ends.
#[cfg(feature = "vulkan")]
struct KeepWarm<'a> {
    pool: &'a ComputePool,
}

#[cfg(feature = "vulkan")]
impl Drop for KeepWarm<'_> {
    fn drop(&mut self) {
        self.pool.set_keep_warm(false);
    }
}

/// One recurrent layer of the device chain, in one submission.
#[cfg(feature = "vulkan")]
fn device_chain_layer_merged(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    layer: usize,
    block: &[f32],
) -> Result<bool, String> {
    let Some(qwen4) = scratch.qwen4.as_mut() else {
        return Ok(false);
    };
    let Some(chain) = qwen4.vulkan_chain.as_mut() else {
        return Ok(false);
    };
    chain.layer_merged(rows, layer, block)?;
    Ok(true)
}

/// Add the shared expert to the routed output, on the host.
///
/// The device's routed output is the routed term; the shared term is added
/// to it here with the same code the host path uses, so both paths see the
/// same number.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn device_chain_shared_expert(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    layer: usize,
    base: usize,
    expert_input: &[f32],
    moe: &Qwen35MoeWeights<'_>,
    moe_cfg: &Qwen35Moe,
    pool: &ComputePool,
) -> Result<(), String> {
    let n_embd = expert_input.len() / rows.max(1);
    // The device's shared expert computed the term. With the scale on the
    // device the routed output it wrote already carries the scaled shared
    // term, and the host has nothing to add. With the scale on the host
    // the term comes back, and the host scales it with the same sigmoid
    // the CPU path uses, so the two paths agree bit for bit.
    let device_term = if crate::vulkan::qwen4_chain::shared_expert_on_device() {
        if device_chain_shared_scale_on_device(scratch) {
            None
        } else {
            Some(device_chain_read_shared_term(scratch, rows)?)
        }
    } else {
        None
    };
    if device_term.is_none() && crate::vulkan::qwen4_chain::shared_expert_on_device() {
        // The device scaled the term itself.
        return Ok(());
    }
    for token in 0..rows {
        let row = &expert_input[token * n_embd..(token + 1) * n_embd];
        let target = &mut scratch.buf[token * n_embd..(token + 1) * n_embd];
        let gate = crate::models::qwen35::trunk::moe::shared_expert_gate(
            moe,
            row,
            &mut scratch.prepared,
            pool,
        )?;
        match &device_term {
            Some(term) => {
                let term = &term[token * n_embd..(token + 1) * n_embd];
                crate::models::qwen35::trunk::moe::add_shared_expert_term(
                    moe,
                    moe_cfg,
                    target,
                    term,
                    gate,
                    layer,
                    base + token,
                )?;
            }
            None => {
                crate::models::qwen35::trunk::moe::add_shared_expert(
                    moe,
                    moe_cfg,
                    row,
                    target,
                    &mut scratch.prepared,
                    pool,
                    gate,
                    layer,
                    base + token,
                )?;
            }
        }
    }
    Ok(())
}

/// Whether the device scales the shared expert's term itself.
#[cfg(feature = "vulkan")]
fn device_chain_shared_scale_on_device(scratch: &Qwen35Scratchpad) -> bool {
    scratch
        .qwen4
        .as_ref()
        .and_then(|q| q.vulkan_chain.as_ref())
        .map(|chain| chain.shared_scale_on_device())
        .unwrap_or(false)
}

/// Read the device's shared expert term back, for the host to scale.
#[cfg(feature = "vulkan")]
fn device_chain_read_shared_term(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
) -> Result<Vec<f32>, String> {
    let chain = scratch
        .qwen4
        .as_mut()
        .and_then(|q| q.vulkan_chain.as_mut())
        .ok_or("the device chain disappeared")?;
    chain.read_shared_term(rows)
}

/// The head of a layer on the device chain.
///
/// Folds the pending block into the residual, mixes the attention block
/// input and projects it, all in one submission. Returns the mixed row the
/// host needs for the sparse attention.
#[cfg(feature = "vulkan")]
fn device_chain_head(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    layer: usize,
    block: &[f32],
) -> Result<Option<Vec<f32>>, String> {
    let Some(qwen4) = scratch.qwen4.as_mut() else {
        return Ok(None);
    };
    let Some(chain) = qwen4.vulkan_chain.as_mut() else {
        return Ok(None);
    };
    chain.layer_head(rows, layer, block)?;
    let mixed = chain.read_mixed(rows)?;
    Ok(Some(mixed))
}

/// Read the projections the head produced.
#[cfg(feature = "vulkan")]
fn device_chain_read_qkv(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
) -> Result<bool, String> {
    let Qwen35Scratchpad {
        qwen4,
        q_buf,
        k_buf,
        v_buf,
        ..
    } = scratch;
    let Some(chain) = qwen4.as_mut().and_then(|q| q.vulkan_chain.as_mut()) else {
        return Ok(false);
    };
    chain.read_qkv(
        rows,
        &mut q_buf[..rows * q_dim],
        &mut k_buf[..rows * k_dim],
        &mut v_buf[..rows * v_dim],
    )?;
    Ok(true)
}

/// The tail of a layer on the device chain.
///
/// Folds the attention output into the residual, mixes the expert block
/// input and runs the experts, all in one submission.
#[cfg(feature = "vulkan")]
fn device_chain_tail(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    layer: usize,
    attn_out: Option<&[f32]>,
) -> Result<bool, String> {
    let Some(qwen4) = scratch.qwen4.as_mut() else {
        return Ok(false);
    };
    let Some(chain) = qwen4.vulkan_chain.as_mut() else {
        return Ok(false);
    };
    chain.layer_tail(rows, layer, attn_out)?;
    Ok(true)
}

/// Read the routed output and the expert block input back.
///
/// The routed output lands in the scratch buffer; the block input is the
/// mixed row the shared expert needs.
#[cfg(feature = "vulkan")]
fn device_chain_read_experts(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    width: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Qwen35Scratchpad { qwen4, buf, .. } = scratch;
    let Some(chain) = qwen4.as_mut().and_then(|q| q.vulkan_chain.as_mut()) else {
        return Ok(None);
    };
    let mixed = chain.read_mixed(rows)?;
    chain.read_moe(rows, &mut buf[..rows * width])?;
    Ok(Some(mixed))
}

/// Fold the pending block output into the device residual on its own.
///
/// The PLE layer reads and writes the residual on the host, so the fold that
/// precedes it cannot wait for the next layer's head.
#[cfg(feature = "vulkan")]
fn device_chain_flush(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    block: &[f32],
) -> Result<bool, String> {
    let Some(qwen4) = scratch.qwen4.as_mut() else {
        return Ok(false);
    };
    let Some(chain) = qwen4.vulkan_chain.as_mut() else {
        return Ok(false);
    };
    chain.flush_pending(rows, block)?;
    Ok(true)
}

/// Read the device residual back for the paths that need it on the host.
#[cfg(feature = "vulkan")]
fn device_chain_read_res(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(qwen4) = scratch.qwen4.as_mut() else {
        return Ok(None);
    };
    let Some(chain) = qwen4.vulkan_chain.as_mut() else {
        return Ok(None);
    };
    Ok(Some(chain.read_res(rows)?))
}

/// Write the host residual back after the host changed it.
#[cfg(feature = "vulkan")]
fn device_chain_write_res(
    scratch: &mut Qwen35Scratchpad,
    rows: usize,
    residual: &[f32],
) -> Result<bool, String> {
    let Some(qwen4) = scratch.qwen4.as_mut() else {
        return Ok(false);
    };
    let Some(chain) = qwen4.vulkan_chain.as_mut() else {
        return Ok(false);
    };
    chain.write_res(rows, residual)?;
    Ok(true)
}

impl<'a> HybridTrunk<'a> {
    /// Qwen4's forward: four residual streams, hyper-connection mixers,
    /// PLE injection and the shared attention / MoE kernels.
    pub(crate) fn forward_qwen4_impl(
        &mut self,
        n_tokens: usize,
        base_position: Option<usize>,
        kv_cache: &mut KvCache,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
        mrope_positions: &[[usize; 4]],
    ) -> Result<Vec<f32>, String> {
        let forward_started = std::time::Instant::now();
        let cfg = &self.config;
        let q4 = cfg
            .qwen4
            .as_ref()
            .ok_or("Qwen4 forward called without qwen4 parameters")?;
        let n_embd = cfg.n_embd;
        let hc = q4.hc;
        let eps = cfg.norm_eps;
        let base = base_position.unwrap_or(0);
        if mrope_positions.len() != n_tokens {
            return Err(format!(
                "Qwen4 position count mismatch: tokens={n_tokens}, positions={}",
                mrope_positions.len()
            ));
        }
        let context_limit = cfg.context_limit();
        let end = base
            .checked_add(n_tokens)
            .ok_or("Qwen4 context length overflow")?;
        if end > context_limit {
            return Err(format!(
                "Qwen4 CPU path supports contexts up to {context_limit} tokens; requested {base}..{end}"
            ));
        }
        if scratch.qwen4.is_none() {
            return Err("Qwen4 forward requires the qwen4 scratch buffers".into());
        }

        // Start with hc identical copies of the token embedding.
        //
        // With the in-layer device path on, the device owns the residual: it
        // is seeded once here and never travels again.
        #[cfg(feature = "vulkan")]
        let device_layers = {
            let on = device_layers(scratch);
            if on {
                let embedding = scratch.x[..n_tokens * n_embd].to_vec();
                device_seed(scratch, self, n_tokens, &embedding)?;
            }
            on
        };
        // The expert tables are uploaded once, on the first forward.
        #[cfg(feature = "vulkan")]
        device_moe_init(scratch, self)?;
        // So are the attention projections.
        #[cfg(feature = "vulkan")]
        device_attn_init(scratch, self)?;
        #[cfg(not(feature = "vulkan"))]
        let device_layers = false;
        // The device chain owns the residual for the whole layer stack too.
        #[cfg(feature = "vulkan")]
        let device_chain = device_chain(scratch);
        // The host has nothing to do between the layers on this path, and
        // the sparse attention wants the pool's workers when it gets there.
        // A parked worker costs tens of microseconds to wake, so the
        // workers keep their cores instead.
        #[cfg(feature = "vulkan")]
        let _keep_warm = if device_chain {
            pool.set_keep_warm(true);
            Some(KeepWarm { pool })
        } else {
            None
        };
        #[cfg(feature = "vulkan")]
        if device_chain {
            let embedding = scratch.x[..n_tokens * n_embd].to_vec();
            device_chain_seed(scratch, self, n_tokens, &embedding)?;
        }
        if !device_layers {
            {
                let qs = scratch.qwen4.as_mut().unwrap();
                for t in 0..n_tokens {
                    let src = &scratch.x[t * n_embd..(t + 1) * n_embd];
                    for s in 0..hc {
                        let dst = &mut qs.hc_res[(t * hc + s) * n_embd..][..n_embd];
                        dst.copy_from_slice(src);
                    }
                }
            }
        }

        for il in 0..cfg.n_layer_impl() {
            if q4.ple_layer == Some(il) {
                // The PLE layer reads and writes the residual on the host,
                // so the device state has to meet it there.
                #[cfg(feature = "vulkan")]
                if device_chain {
                    // The fold of the previous layer cannot wait for this
                    // layer's head: the PLE layer needs the residual now.
                    let block = scratch.buf[..n_tokens * n_embd].to_vec();
                    device_chain_flush(scratch, n_tokens, &block)?;
                    let residual = device_chain_read_res(scratch, n_tokens)?.unwrap();
                    copy_residual(scratch, &residual);
                }
                #[cfg(feature = "vulkan")]
                if device_layers {
                    let residual = device_read_res(scratch, n_tokens)?.unwrap();
                    copy_residual(scratch, &residual);
                }
                #[cfg(feature = "parity-trace")]
                trace_residual("qwen4.hc_res_ple_in", il, n_tokens, hc, n_embd, scratch);
                let t_ple = std::time::Instant::now();
                self.forward_qwen4_ple(il, n_tokens, base, scratch, pool)?;
                let ple_us = t_ple.elapsed().as_micros();
                #[cfg(feature = "parity-trace")]
                trace_residual("qwen4.hc_res_ple_out", il, n_tokens, hc, n_embd, scratch);
                #[cfg(feature = "vulkan")]
                if device_chain {
                    let residual = scratch.qwen4.as_ref().unwrap().hc_res.clone();
                    device_chain_write_res(scratch, n_tokens, &residual)?;
                }
                #[cfg(feature = "vulkan")]
                if device_layers {
                    let residual = scratch.qwen4.as_ref().unwrap().hc_res.clone();
                    device_write_res(scratch, n_tokens, &residual)?;
                }
                if std::env::var_os("RMI_QWEN4_STAGE_TRACE").is_some() {
                    eprintln!("[qwen4 ple] layer {il}: {ple_us} us");
                }
            }
            self.forward_qwen4_block(
                &self.layers[il],
                il,
                il,
                cfg.n_layer_impl(),
                cfg.is_recurrent[il],
                base,
                kv_cache,
                scratch,
                pool,
                mrope_positions,
                true,
            )?;
        }

        // The final mixer runs on the host, so the residual comes back.
        #[cfg(feature = "vulkan")]
        let t_read_res = std::time::Instant::now();
        #[cfg(feature = "vulkan")]
        if device_chain {
            let residual = device_chain_read_res(scratch, n_tokens)?.unwrap();
            copy_residual(scratch, &residual);
        }
        #[cfg(feature = "vulkan")]
        if device_layers {
            let residual = device_read_res(scratch, n_tokens)?.unwrap();
            copy_residual(scratch, &residual);
        }
        let read_res_us = {
            #[cfg(feature = "vulkan")]
            {
                t_read_res.elapsed().as_micros()
            }
            #[cfg(not(feature = "vulkan"))]
            {
                0
            }
        };

        // Final hyper-connection mixer acts as the output norm.
        let t_hc_mix = std::time::Instant::now();
        let (hidden, _) = {
            let head = self.qwen4.as_ref().ok_or("Qwen4 head mixer missing")?;
            hc_mix(
                scratch,
                q4,
                n_embd,
                &head.hc_head_norm,
                &head.hc_head_down,
                None,
                &head.hc_head_up,
                n_tokens,
                eps,
                pool,
            )?
        };
        let hc_mix_us = t_hc_mix.elapsed().as_micros();
        scratch.normed_buf[..n_tokens * n_embd].copy_from_slice(&hidden);

        let last = &scratch.normed_buf[(n_tokens - 1) * n_embd..n_tokens * n_embd];
        if last.iter().any(|v| !v.is_finite()) {
            return Err("Qwen4 final mixer returned a non-finite hidden row".into());
        }
        let mut result = vec![0.0f32; cfg.vocab_size];
        #[cfg(feature = "vulkan")]
        {
            let t_vocab = std::time::Instant::now();
            let qs = scratch.qwen4.as_mut().unwrap();
            let stream_width = hc * n_embd;
            let raw_last = &qs.hc_res[(n_tokens - 1) * stream_width..n_tokens * stream_width];
            if crate::vulkan::qwen4::VulkanOutput::try_forward(
                &mut qs.vulkan_output,
                &self.output_weight,
                last,
                Some((self, raw_last)),
                &mut result,
            ) {
                #[cfg(feature = "parity-trace")]
                trace_head_logits(end - 1, &result);
                if std::env::var_os("RMI_QWEN4_STAGE_TRACE").is_some() {
                    eprintln!(
                        "[qwen4 tail] read_res {read_res_us} us, hc_mix {hc_mix_us} us, \
                         vocab {} us",
                        t_vocab.elapsed().as_micros()
                    );
                }
                report_stage_timings(forward_started);
                return Ok(result);
            }
        }
        #[cfg(feature = "vulkan")]
        let timed_head = std::env::var_os("RMI_COMPUTE_TRACE").map(|_| std::time::Instant::now());
        let head_started = std::time::Instant::now();
        self.output_weight.quantize_and_matmul_with_scratch(
            last,
            &mut scratch.q8k_buf,
            &mut scratch.q8_buf,
            &mut scratch.scale_buf,
            &mut scratch.matmul_out,
            pool,
        );
        let n = scratch.matmul_out.len().min(cfg.vocab_size);
        result[..n].copy_from_slice(&scratch.matmul_out[..n]);
        add_stage_time(|t| &mut t.head_us, head_started);
        #[cfg(feature = "vulkan")]
        if let Some(started) = timed_head {
            eprintln!(
                "qwen4.output backend=Cpu elapsed_us={} state=cpu_trunk",
                started.elapsed().as_micros()
            );
        }
        #[cfg(feature = "parity-trace")]
        trace_head_logits(end - 1, &result);
        report_stage_timings(forward_started);
        Ok(result)
    }

    /// Apply one HC attention/FFN block to the current residual streams.
    /// The draft block supplies separate weights and cache slot zero.
    #[allow(clippy::too_many_arguments)]
    fn forward_qwen4_block(
        &self,
        layer: &crate::models::qwen35::trunk::weights::Qwen35LayerWeights<'a>,
        il: usize,
        cache_slot: usize,
        cache_layers: usize,
        recurrent: bool,
        base: usize,
        kv_cache: &mut KvCache,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
        mrope_positions: &[[usize; 4]],
        need_branch_output: bool,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let q4 = cfg.qwen4.as_ref().ok_or("missing Qwen4 config")?;
        let n_embd = cfg.n_embd;
        let hc = q4.hc;
        let eps = cfg.norm_eps;
        let n_tokens = mrope_positions.len();
        let ql = layer
            .qwen4
            .as_ref()
            .ok_or_else(|| format!("Qwen4 layer {il} has no HC weights"))?;
        if recurrent && !need_branch_output {
            return Err("Qwen4 draft cache replay requires a dense attention layer".into());
        }
        // The device chain owns the layer's device work: the mixers, the
        // projections and the experts go into two submissions, and the host
        // keeps the sparse attention and the shared expert between them.
        //
        // The MTP head is the exception: it is a block of its own, and the
        // chain knows only the trunk's layers.
        #[cfg(feature = "vulkan")]
        if device_chain(scratch) && !device_draft_on_host(scratch) {
            return self.forward_qwen4_block_chain(
                layer,
                il,
                cache_slot,
                cache_layers,
                recurrent,
                base,
                kv_cache,
                scratch,
                pool,
                mrope_positions,
                need_branch_output,
            );
        }
        let mix_started = std::time::Instant::now();
        let (mixed, inject) = {
            #[cfg(feature = "vulkan")]
            let device = device_mix(scratch, n_tokens, il * 2)?;
            #[cfg(not(feature = "vulkan"))]
            let device: Option<Vec<f32>> = None;
            match device {
                Some(rows) => {
                    add_stage_time(|t| &mut t.device_us, mix_started);
                    (rows, None)
                }
                None => {
                    let (mixed, inject) = hc_mix(
                        scratch,
                        q4,
                        n_embd,
                        &ql.hc_attn_norm,
                        &ql.hc_attn_down,
                        need_branch_output.then_some(&ql.hc_attn_inject),
                        &ql.hc_attn_up,
                        n_tokens,
                        eps,
                        pool,
                    )?;
                    add_stage_time(|t| &mut t.mix_us, mix_started);
                    (mixed, Some(inject))
                }
            }
        };
        let mixed = perturb_block_input(mixed);
        let input = &mixed;
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("qwen4.hc_mixed") {
            crate::parity_trace::report(crate::parity_trace::checkpoint_rows(
                "qwen4.hc_mixed",
                Some(il),
                &[n_tokens, n_embd],
                &mixed,
            ));
        }
        let attention_started = std::time::Instant::now();
        let attn_out = if recurrent {
            self.forward_recurrent_layer(
                il,
                cache_slot,
                crate::models::qwen35::trunk::forward::RecurrentInput::Project(input),
                n_tokens,
                scratch,
                pool,
                false,
                false,
                // This checkpoint's GDN graph uses RMSNorm(eps / width)
                // followed by 1/sqrt(width), not the epsilon-floor L2
                // normalization of the older Qwen3.5 runtime here.
                Some(crate::models::qwen35::trunk::util::l2_norm_legacy),
                #[cfg(feature = "parity-trace")]
                false,
            )?
        } else {
            let selected = if let Some(qsa) = &ql.qsa {
                let cache = &mut scratch.qwen4.as_mut().unwrap().qsa[cache_slot];
                if need_branch_output {
                    Some(qsa.select(
                        cache,
                        &mut scratch.prepared,
                        input,
                        base,
                        mrope_positions,
                        cfg,
                        pool,
                    )?)
                } else {
                    qsa.append_keys(
                        cache,
                        &mut scratch.prepared,
                        input,
                        base,
                        mrope_positions,
                        cfg,
                        pool,
                    )?;
                    None
                }
            } else {
                None
            };
            #[cfg(feature = "parity-trace")]
            if let Some(rows) = &selected {
                if crate::parity_trace::enabled("qwen4.qsa_sparse_rows") {
                    let observed: Vec<_> = rows
                        .iter()
                        .enumerate()
                        .filter(|(_, indices)| !indices.is_empty())
                        .flat_map(|(row, indices)| [il, base + row + 1, indices.len()])
                        .collect();
                    if !observed.is_empty() {
                        crate::parity_trace::report(crate::parity_trace::usize_values(
                            "qwen4.qsa_sparse_rows",
                            &[observed.len() / 3, 3],
                            &observed,
                        ));
                    }
                }
            }
            self.forward_dense_attn_layer_with(
                layer,
                il,
                cache_slot,
                cache_layers,
                input,
                n_tokens,
                kv_cache,
                scratch,
                pool,
                mrope_positions,
                Some(base),
                self.interleaved_mrope,
                None,
                selected.as_deref(),
                !need_branch_output,
                #[cfg(feature = "parity-trace")]
                false,
            )
        };
        add_stage_time(|t| &mut t.attention_us, attention_started);

        if !need_branch_output {
            // Only original KV/indexer rows are visible to later draft rows.
            return Ok(());
        }
        let mix_started = std::time::Instant::now();
        let (mixed, inject) = {
            #[cfg(feature = "vulkan")]
            let device = device_combine_and_mix(scratch, n_tokens, &attn_out, il * 2 + 1)?;
            #[cfg(not(feature = "vulkan"))]
            let device: Option<Vec<f32>> = None;
            match device {
                Some(rows) => {
                    add_stage_time(|t| &mut t.device_us, mix_started);
                    (rows, None)
                }
                None => {
                    {
                        let qs = scratch.qwen4.as_mut().unwrap();
                        hc_combine(
                            &mut qs.hc_res,
                            &attn_out,
                            inject.as_ref().ok_or("missing Qwen4 injection weights")?,
                            n_tokens,
                            hc,
                            n_embd,
                        );
                    }
                    let (mixed, inject) = hc_mix(
                        scratch,
                        q4,
                        n_embd,
                        &ql.hc_ffn_norm,
                        &ql.hc_ffn_down,
                        Some(&ql.hc_ffn_inject),
                        &ql.hc_ffn_up,
                        n_tokens,
                        eps,
                        pool,
                    )?;
                    add_stage_time(|t| &mut t.mix_us, mix_started);
                    (mixed, Some(inject))
                }
            }
        };
        let moe = layer
            .moe
            .as_ref()
            .ok_or_else(|| format!("Qwen4 layer {il} has no routed experts"))?;
        let moe_cfg = cfg
            .moe
            .as_ref()
            .ok_or("Qwen4 requires qwen35moe expert parameters")?;
        let moe_started = std::time::Instant::now();
        #[cfg(feature = "vulkan")]
        let device_moe_done = device_moe(
            scratch, il, n_tokens, base, n_embd, &mixed, moe, moe_cfg, pool,
        )?;
        #[cfg(not(feature = "vulkan"))]
        let device_moe_done = false;
        if !device_moe_done {
            for token in 0..n_tokens {
                let offset = token * n_embd;
                forward_qwen35moe_token(
                    moe,
                    moe_cfg,
                    moe_cfg.weights_scale,
                    &mixed[offset..offset + n_embd],
                    &mut scratch.buf[offset..offset + n_embd],
                    &mut scratch.prepared,
                    pool,
                    il,
                    base + token,
                )?;
            }
        }
        add_stage_time(|t| &mut t.moe_us, moe_started);
        let combine_started = std::time::Instant::now();
        #[cfg(feature = "vulkan")]
        let combined = {
            let block = scratch.buf[..n_tokens * n_embd].to_vec();
            device_combine(scratch, n_tokens, &block)?
        };
        #[cfg(not(feature = "vulkan"))]
        let combined = false;
        if !combined {
            let qs = scratch.qwen4.as_mut().unwrap();
            hc_combine(
                &mut qs.hc_res,
                &scratch.buf[..n_tokens * n_embd],
                inject.as_ref().ok_or("missing Qwen4 injection weights")?,
                n_tokens,
                hc,
                n_embd,
            );
            add_stage_time(|t| &mut t.combine_us, combine_started);
        } else {
            add_stage_time(|t| &mut t.device_us, combine_started);
        }
        Ok(())
    }

    /// One block of the device chain.
    ///
    /// The device owns the mixers, the projections and the experts; the host
    /// keeps the sparse attention (the normalisation, the rotary embedding,
    /// the cache and the reduction over the selected blocks) and the shared
    /// expert. Those two are what the two submissions are cut around.
    #[cfg(feature = "vulkan")]
    #[allow(clippy::too_many_arguments)]
    fn forward_qwen4_block_chain(
        &self,
        layer: &crate::models::qwen35::trunk::weights::Qwen35LayerWeights<'a>,
        il: usize,
        cache_slot: usize,
        cache_layers: usize,
        recurrent: bool,
        base: usize,
        kv_cache: &mut KvCache,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
        mrope_positions: &[[usize; 4]],
        need_branch_output: bool,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let n_tokens = mrope_positions.len();
        let ql = layer
            .qwen4
            .as_ref()
            .ok_or_else(|| format!("Qwen4 layer {il} has no HC weights"))?;

        // The head: fold the pending block into the residual, mix the
        // attention block input and project it. One submission.
        let block: Vec<f32> = if il == 0 {
            Vec::new()
        } else {
            scratch.buf[..n_tokens * n_embd].to_vec()
        };
        // The head is the device's work like the rest of the layer, so it
        // belongs to the same stage: leaving it out made the "other"
        // bucket look like waste when it was the dense layers' head.
        let head_started = std::time::Instant::now();
        // A recurrent layer has no host work between its head and its tail,
        // so the whole layer fits in one submission.
        if recurrent && device_chain_merge(scratch) {
            let moe = layer
                .moe
                .as_ref()
                .ok_or_else(|| format!("Qwen4 layer {il} has no routed experts"))?;
            let moe_cfg = cfg
                .moe
                .as_ref()
                .ok_or("Qwen4 requires qwen35moe expert parameters")?;
            let moe_started = std::time::Instant::now();
            device_chain_layer_merged(scratch, n_tokens, il, &block)?;
            let expert_input = device_chain_read_experts(scratch, n_tokens, n_embd)?
                .ok_or("the device chain disappeared")?;

            // The host always scales the shared expert: with the device's
            // shared expert the term comes back from the device, and
            // without it the host computes the term itself.
            device_chain_shared_expert(
                scratch,
                n_tokens,
                il,
                base,
                &expert_input,
                moe,
                moe_cfg,
                pool,
            )?;
            add_stage_time(|t| &mut t.moe_us, moe_started);
            return Ok(());
        }
        let mixed = device_chain_head(scratch, n_tokens, il, &block)?
            .ok_or("the device chain disappeared")?;
        add_stage_time(|t| &mut t.moe_us, head_started);
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("qwen4.hc_mixed") {
            crate::parity_trace::report(crate::parity_trace::checkpoint_rows(
                "qwen4.hc_mixed",
                Some(il),
                &[n_tokens, n_embd],
                &mixed,
            ));
        }
        let input = &mixed;

        let attention_started = std::time::Instant::now();
        let attn_out = if recurrent {
            // The recurrent layer ran on the device, with its state there:
            // its output never comes back to the host.
            None
        } else {
            let n_embd_head = cfg.n_embd_head();
            let q_dim = n_embd_head * cfg.n_head * 2;
            let k_dim = n_embd_head * cfg.n_head_kv;
            let v_dim = n_embd_head * cfg.n_head_kv;
            // The projections came out of the device's head submission, so
            // the host reads them instead of projecting them again.
            device_chain_read_qkv(scratch, n_tokens, q_dim, k_dim, v_dim)?;
            scratch.qwen4.as_mut().unwrap().chain_projected = true;
            let selected = if let Some(qsa) = &ql.qsa {
                let cache = &mut scratch.qwen4.as_mut().unwrap().qsa[cache_slot];
                if need_branch_output {
                    Some(qsa.select(
                        cache,
                        &mut scratch.prepared,
                        input,
                        base,
                        mrope_positions,
                        cfg,
                        pool,
                    )?)
                } else {
                    qsa.append_keys(
                        cache,
                        &mut scratch.prepared,
                        input,
                        base,
                        mrope_positions,
                        cfg,
                        pool,
                    )?;
                    None
                }
            } else {
                None
            };
            let out = self.forward_dense_attn_layer_with(
                layer,
                il,
                cache_slot,
                cache_layers,
                input,
                n_tokens,
                kv_cache,
                scratch,
                pool,
                mrope_positions,
                Some(base),
                self.interleaved_mrope,
                None,
                selected.as_deref(),
                !need_branch_output,
                #[cfg(feature = "parity-trace")]
                false,
            );
            scratch.qwen4.as_mut().unwrap().chain_projected = false;
            Some(out)
        };
        add_stage_time(|t| &mut t.attention_us, attention_started);

        if !need_branch_output {
            // Only original KV/indexer rows are visible to later draft rows.
            return Ok(());
        }

        // The tail: fold the attention output into the residual, mix the
        // expert block input and run the experts. One submission.
        let moe_started = std::time::Instant::now();
        device_chain_tail(scratch, n_tokens, il, attn_out.as_deref())?;
        let moe = layer
            .moe
            .as_ref()
            .ok_or_else(|| format!("Qwen4 layer {il} has no routed experts"))?;
        let moe_cfg = cfg
            .moe
            .as_ref()
            .ok_or("Qwen4 requires qwen35moe expert parameters")?;
        // With the scale on the device the host has nothing to read: the
        // device copied the block itself and the shared term is already in
        // it.
        if !device_chain_shared_scale_on_device(scratch) {
            let expert_input = device_chain_read_experts(scratch, n_tokens, n_embd)?
                .ok_or("the device chain disappeared")?;
            // The shared expert is the host's unless the device ran it: the
            // device's routed output is the routed term, and the shared term
            // is added to it here with the same code the host path uses, so
            // both paths see the same number.
            // The host always scales the shared expert: with the device's
            // shared expert the term comes back from the device, and
            // without it the host computes the term itself.
            device_chain_shared_expert(
                scratch,
                n_tokens,
                il,
                base,
                &expert_input,
                moe,
                moe_cfg,
                pool,
            )?;
        }
        add_stage_time(|t| &mut t.moe_us, moe_started);
        Ok(())
    }

    /// The appended MTP block takes the previous row's pre-mixer residual
    /// streams, and embeds the token at this row. Its KV and QSA state belong
    /// to the draft, never the trunk. Cache-only catch-up skips MoE and logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_qwen4_mtp(
        &self,
        token: u32,
        hidden: &[f32],
        position: usize,
        kv_cache: &mut KvCache,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
        output: bool,
        head: Option<&mut Option<crate::vulkan::qwen4::VulkanOutput>>,
    ) -> Result<Option<crate::models::qwen35::trunk::mtp::MtpDraft>, String> {
        let _suspend = StageSuspend::new();
        let _cpu = crate::compute::ComputePolicy::Cpu.cpu_scope();
        let cfg = &self.config;
        let q4 = cfg.qwen4.as_ref().ok_or("MTP requires Qwen4 config")?;
        let mtp = self
            .qwen4_mtp
            .as_ref()
            .ok_or("Qwen4 checkpoint has no MTP head")?;
        let width = cfg.n_embd;
        let hc_width = q4.hc * width;
        if hidden.len() != hc_width || hidden.iter().any(|v| !v.is_finite()) {
            return Err("invalid pre-mixer Qwen4 MTP hidden row".into());
        }

        let mut embedding = self.embed_tokens(&[token])?;
        rms_norm_inplace(&mut embedding, &mtp.enorm, cfg.norm_eps);
        #[cfg(feature = "parity-trace")]
        {
            let checkpoint = if output {
                "qwen4.mtp_h_input"
            } else {
                "qwen4.mtp_replay_h_input"
            };
            if crate::parity_trace::enabled(checkpoint) {
                crate::parity_trace::report(crate::parity_trace::checkpoint_at(
                    checkpoint,
                    None,
                    Some(position),
                    &[q4.hc, width],
                    hidden,
                ));
            }
        }
        let (pairs, _normalized) =
            mtp_projection_input(&embedding, hidden, &mtp.hnorm, cfg.norm_eps);
        #[cfg(feature = "parity-trace")]
        if output && crate::parity_trace::enabled("qwen4.mtp_h_norm") {
            crate::parity_trace::report(crate::parity_trace::checkpoint_at(
                "qwen4.mtp_h_norm",
                None,
                Some(position),
                &[q4.hc, width],
                &_normalized,
            ));
        }
        let qs = scratch
            .qwen4
            .as_mut()
            .ok_or("missing Qwen4 draft scratch")?;
        scratch.prepared.prepare(
            &pairs,
            q4.hc,
            width * 2,
            mtp.eh_proj.needs_q8_0_activation(),
            mtp.eh_proj.uses_q8_k(),
        )?;
        scratch
            .prepared
            .matmul(&mtp.eh_proj, &pairs, &mut qs.hc_res[..hc_width], pool)?;
        let projected = &qs.hc_res[..hc_width];
        if projected.iter().any(|v| !v.is_finite()) {
            return Err("Qwen4 MTP projected a non-finite residual".into());
        }
        #[cfg(feature = "parity-trace")]
        if output && crate::parity_trace::enabled("qwen4.mtp_eh_proj") {
            crate::parity_trace::report(crate::parity_trace::checkpoint_at(
                "qwen4.mtp_eh_proj",
                None,
                Some(position),
                &[q4.hc, width],
                projected,
            ));
        }
        // The draft block runs on the host and must not land in the trunk's
        // account.
        // The draft block runs on the host: the chain knows only the
        // trunk's layers, and the head is a block of its own.
        #[cfg(feature = "vulkan")]
        if let Some(qwen4) = scratch.qwen4.as_mut() {
            qwen4.draft_on_host = true;
        }
        let block = self.forward_qwen4_block(
            &mtp.layer,
            cfg.n_layer_impl(),
            0,
            1,
            false,
            position,
            kv_cache,
            scratch,
            pool,
            &[[position, position, position, 0]],
            output,
        );
        #[cfg(feature = "vulkan")]
        if let Some(qwen4) = scratch.qwen4.as_mut() {
            qwen4.draft_on_host = false;
        }
        block?;
        if !output {
            return Ok(None);
        }
        let hidden = scratch.qwen4.as_ref().unwrap().hc_res[..hc_width].to_vec();
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("qwen4.mtp_h_nextn") {
            crate::parity_trace::report(crate::parity_trace::checkpoint_at(
                "qwen4.mtp_h_nextn",
                None,
                Some(position),
                &[q4.hc, width],
                &hidden,
            ));
        }
        let (mixed, _) = hc_mix(
            scratch,
            q4,
            width,
            &mtp.hc_head_norm,
            &mtp.hc_head_down,
            None,
            &mtp.hc_head_up,
            1,
            cfg.norm_eps,
            pool,
        )?;
        if mixed.iter().chain(&hidden).any(|v| !v.is_finite()) {
            return Err("Qwen4 draft returned non-finite hidden values".into());
        }
        let mut logits = vec![0.0; cfg.vocab_size];
        // The draft's vocabulary projection goes to the device when there
        // is one: the device reads the row and writes the logits, and it
        // is faster than the host's own matmul (2.7 ms against 6.1 ms for
        // one row of this model's vocabulary). The head lives in the
        // session's scratch, not in the draft's, so the caller hands it
        // over.
        #[cfg(feature = "vulkan")]
        let device_logits = match head {
            Some(head) => crate::vulkan::qwen4::VulkanOutput::try_vocabulary_forward(
                head,
                &self.output_weight,
                &mixed,
                &mut logits,
            ),
            None => false,
        };
        #[cfg(not(feature = "vulkan"))]
        let device_logits = false;
        if !device_logits {
            self.output_weight.quantize_and_matmul_with_scratch(
                &mixed,
                &mut scratch.q8k_buf,
                &mut scratch.q8_buf,
                &mut scratch.scale_buf,
                &mut logits,
                pool,
            );
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("Qwen4 draft returned non-finite logits".into());
        }
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("qwen4.mtp_logits") {
            crate::parity_trace::report(crate::parity_trace::checkpoint_at(
                "qwen4.mtp_logits",
                None,
                Some(position),
                &[1, cfg.vocab_size],
                &logits,
            ));
        }
        Ok(Some(crate::models::qwen35::trunk::mtp::MtpDraft {
            logits,
            hidden,
        }))
    }

    /// PLE n-gram hash embedding injection for one layer.
    fn forward_qwen4_ple(
        &self,
        il: usize,
        n_tokens: usize,
        base_position: usize,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let q4 = cfg.qwen4.as_ref().ok_or("missing qwen4 params")?;
        let qs = scratch.qwen4.as_mut().ok_or("missing qwen4 scratch")?;
        let layer = &self.layers[il];
        let ql = layer.qwen4.as_ref().ok_or("missing qwen4 layer")?;
        let head = self.qwen4.as_ref().ok_or("missing qwen4 head weights")?;
        let n_embd = cfg.n_embd;
        let hc = q4.hc;
        let hc_dim = hc * n_embd;
        let eps = cfg.norm_eps;
        let n_heads = q4.n_ple_heads();
        let per_gram = q4.ple_heads_per_ngram;
        let row_dim = q4.ple_row_dim;
        let ple_width = n_heads * row_dim;
        let table = head
            .per_layer_tok_embd
            .as_ref()
            .ok_or("missing PLE table")?;

        // 1. Hash the token n-grams into table rows.
        if qs.ple_tokens.len() < base_position + n_tokens {
            return Err("Qwen4 PLE token history does not cover this input chunk".into());
        }
        let mut rows = vec![0u32; n_tokens * n_heads];
        for i in 0..n_tokens {
            let position = base_position + i;
            let own = qs.ple_tokens[position];
            let mut ctx = [q4.ple_eos_token_id; 8];
            let ngram = q4.ple_ngram_size;
            ctx[0] = own;
            let mut cut = false;
            for s in 1..ngram {
                let token = if cut {
                    q4.ple_eos_token_id
                } else {
                    position
                        .checked_sub(s)
                        .map(|previous| qs.ple_tokens[previous])
                        .unwrap_or(q4.ple_eos_token_id)
                };
                cut = cut || token == q4.ple_eos_token_id;
                ctx[s] = if cut { q4.ple_eos_token_id } else { token };
            }
            for n in 2..=ngram {
                let mut mixed = (ctx[0] as u64).wrapping_mul(q4.ple_layer_multipliers[0]);
                for j in 1..n {
                    mixed ^= (ctx[j] as u64).wrapping_mul(q4.ple_layer_multipliers[j]);
                }
                let base = (n - 2) * per_gram;
                for g in 0..per_gram {
                    let h = base + g;
                    let vocab = q4.ple_head_vocab_sizes[h] as u64;
                    let offset = q4.ple_head_offsets[h] as u64;
                    rows[i * n_heads + h] = ((mixed % vocab) + offset) as u32;
                }
            }
        }
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("qwen4.ple_rows") {
            let indices = rows.iter().map(|&row| row as usize).collect::<Vec<_>>();
            crate::parity_trace::report(crate::parity_trace::usize_values(
                "qwen4.ple_rows",
                &[n_tokens, n_heads],
                &indices,
            ));
        }
        for (i, row) in rows.iter().enumerate() {
            let dst = &mut qs.ple_emb[i * row_dim..(i + 1) * row_dim];
            table.embedding_lookup(*row, dst);
            if let Some(scale) = head.per_layer_tok_embd_scale {
                for value in dst.iter_mut() {
                    *value *= scale;
                }
            }
        }

        // 2. PLE key/value projections.
        {
            let prepared = &mut scratch.prepared;
            let key = ql.ple_key.as_ref().ok_or("missing PLE key")?;
            let emb = &qs.ple_emb[..n_tokens * ple_width];
            prepared.prepare(
                emb,
                n_tokens,
                ple_width,
                key.needs_q8_0_activation(),
                key.uses_q8_k(),
            )?;
            prepared.matmul(key, emb, &mut qs.ple_key[..n_tokens * hc_dim], pool)?;
            let value = ql.ple_value.as_ref().ok_or("missing PLE value")?;
            prepared.prepare(
                emb,
                n_tokens,
                ple_width,
                value.needs_q8_0_activation(),
                value.uses_q8_k(),
            )?;
            prepared.matmul(value, emb, &mut qs.ple_value[..n_tokens * n_embd], pool)?;
        }

        // 3. Per-stream gated norm against the residual stream.
        let norm_key = ql.ple_norm_key.as_ref().ok_or("missing PLE key norm")?;
        let norm_query = ql.ple_norm_query.as_ref().ok_or("missing PLE query norm")?;
        let norm_conv = ql.ple_norm_conv.as_ref().ok_or("missing PLE conv norm")?;
        {
            let res = &qs.hc_res;
            for t in 0..n_tokens {
                for s in 0..hc {
                    let key_slice = &mut qs.ple_key[(t * hc + s) * n_embd..][..n_embd];
                    rms_norm_inplace(key_slice, &norm_key[s * n_embd..][..n_embd], eps);
                    let qslice = &mut qs.ple_query[(t * hc + s) * n_embd..][..n_embd];
                    qslice.copy_from_slice(&res[(t * hc + s) * n_embd..][..n_embd]);
                    rms_norm_inplace(qslice, &norm_query[s * n_embd..][..n_embd], eps);
                }
            }
        }
        #[cfg(feature = "parity-trace")]
        let mut ple_gates = vec![0.0f32; n_tokens * hc];
        for t in 0..n_tokens {
            for s in 0..hc {
                let key_slice = &qs.ple_key[(t * hc + s) * n_embd..][..n_embd];
                let query_slice = &qs.ple_query[(t * hc + s) * n_embd..][..n_embd];
                let dot: f32 = key_slice.iter().zip(query_slice).map(|(a, b)| a * b).sum();
                let score = dot / (n_embd as f32).sqrt();
                let magnitude = score.abs().max(1e-6).sqrt();
                let gate = 1.0 / (1.0 + (-(score.signum() * magnitude)).exp());
                #[cfg(feature = "parity-trace")]
                {
                    ple_gates[t * hc + s] = gate;
                }
                for e in 0..n_embd {
                    qs.ple_gated[(t * hc + s) * n_embd + e] = qs.ple_value[t * n_embd + e] * gate;
                }
            }
        }
        // The gate is a sign function of the score: a rounding-level change
        // in the residual can flip it, so the gates are worth comparing.
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("qwen4.ple_gates") {
            crate::parity_trace::report(crate::parity_trace::checkpoint_rows(
                "qwen4.ple_gates",
                Some(il),
                &[n_tokens, hc],
                &ple_gates,
            ));
        }

        // 4. Grouped norm then depthwise causal conv, dilated by the n-gram size.
        for t in 0..n_tokens {
            for s in 0..hc {
                qs.ple_conv[(t * hc + s) * n_embd..][..n_embd]
                    .copy_from_slice(&qs.ple_gated[(t * hc + s) * n_embd..][..n_embd]);
                rms_norm_inplace(
                    &mut qs.ple_conv[(t * hc + s) * n_embd..][..n_embd],
                    &norm_conv[s * n_embd..][..n_embd],
                    eps,
                );
            }
        }

        let kern = q4.ple_conv_kernel;
        let dilation = q4.ple_ngram_size;
        let hist = (kern - 1) * dilation;
        let conv_w = ql.ple_conv1d.as_ref().ok_or("missing PLE conv weight")?;
        let history = &qs.ple_conv_state;
        let normalized = &qs.ple_conv;
        let hist_len = hist;
        let mut conv_out = vec![0.0f32; n_tokens * hc_dim];
        for c in 0..hc_dim {
            for t in 0..n_tokens {
                let mut acc = 0.0f32;
                for k in 0..kern {
                    let pos = t as isize + hist_len as isize - ((kern - 1 - k) * dilation) as isize;
                    if pos < 0 {
                        continue;
                    }
                    let value = if (pos as usize) < hist_len {
                        history[pos as usize * hc_dim + c]
                    } else {
                        let row = pos as usize - hist_len;
                        if row >= n_tokens {
                            0.0
                        } else {
                            normalized[row * hc_dim + c]
                        }
                    };
                    acc += conv_w[c * kern + k] * value;
                }
                conv_out[t * hc_dim + c] = acc;
            }
        }
        silu_inplace(&mut conv_out);
        let res = &mut qs.hc_res;
        for t in 0..n_tokens {
            for s in 0..hc {
                for e in 0..n_embd {
                    let idx = (t * hc + s) * n_embd + e;
                    res[idx] += qs.ple_gated[idx] + conv_out[t * hc_dim + s * n_embd + e];
                }
            }
        }
        // Update the conv history: the last hist rows of [history; normalized].
        let mut new_history = vec![0.0f32; hist_len * hc_dim];
        for r in 0..hist_len {
            let pos = n_tokens + r;
            for c in 0..hc_dim {
                new_history[r * hc_dim + c] = if pos < hist_len {
                    history[pos * hc_dim + c]
                } else {
                    let row = pos - hist_len;
                    if row < n_tokens {
                        normalized[row * hc_dim + c]
                    } else {
                        0.0
                    }
                };
            }
        }
        qs.ple_conv_state = new_history;
        Ok(())
    }
}

#[cfg(feature = "parity-trace")]
fn trace_head_logits(step: usize, logits: &[f32]) {
    use crate::parity_trace::{checkpoint_at, enabled, report};
    const NAME: &str = "qwen4.output_logits";
    if enabled(NAME) {
        report(checkpoint_at(
            NAME,
            None,
            Some(step),
            &[1, logits.len()],
            logits,
        ));
    }
}

/// Unlike the grouped HC mixer, the draft's pre-FC hidden RMS is over the
/// entire residual. See llama.cpp 0a069810e / Qwen4 MTP.
fn mtp_projection_input(
    embedding: &[f32],
    hidden: &[f32],
    gamma: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let width = embedding.len();
    let mut normalized = hidden.to_vec();
    rms_norm_inplace(&mut normalized, gamma, eps);
    let mut pairs = vec![0.0; 2 * hidden.len()];
    for (pair, stream) in pairs
        .chunks_exact_mut(2 * width)
        .zip(normalized.chunks_exact(width))
    {
        pair[..width].copy_from_slice(embedding);
        pair[width..].copy_from_slice(stream);
    }
    (pairs, normalized)
}

#[cfg(test)]
#[test]
fn qwen4_mtp_normalizes_all_streams_before_projection() {
    // The old per-stream RMS erases the factor-of-three amplitude between
    // streams in this input. Full-width RMS preserves it before applying gamma.
    let hidden = [1.0, -1.0, 3.0, -3.0];
    let gamma = [1.0, 2.0, 0.5, 1.5];
    let (pairs, normalized) = mtp_projection_input(&[7.0, 8.0], &hidden, &gamma, 1e-6);
    let scale = (5.0f32 + 1e-6).sqrt().recip();
    for (index, (&value, &weight)) in hidden.iter().zip(&gamma).enumerate() {
        assert!((normalized[index] - value * weight * scale).abs() < 1e-6);
    }
    assert_eq!(&pairs[0..2], &[7.0, 8.0]);
    assert_eq!(&pairs[4..6], &[7.0, 8.0]);
    assert_eq!(&pairs[2..4], &normalized[..2]);
    assert_eq!(&pairs[6..8], &normalized[2..]);
}

/// Hyper-connection mix: grouped RMS over each stream, low-rank gate and the
/// per-stream injection weights.
fn hc_mix(
    scratch: &mut Qwen35Scratchpad,
    q4: &Qwen4Params,
    n_embd: usize,
    norm_w: &[f32],
    down: &Weight<'_>,
    inject_w: Option<&Weight<'_>>,
    up: &Weight<'_>,
    n_tokens: usize,
    eps: f32,
    pool: &ComputePool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let hc = q4.hc;
    let hc_dim = hc * n_embd;
    let low_rank = q4.hc_low_rank;
    let mut mixed = vec![0.0f32; n_tokens * n_embd];
    let mut inject = vec![0.0f32; n_tokens * hc];
    {
        let Qwen35Scratchpad {
            qwen4: Some(qs),
            prepared,
            ..
        } = scratch
        else {
            return Err("missing qwen4 scratch".into());
        };
        for t in 0..n_tokens {
            for s in 0..hc {
                let dst = &mut qs.hc_norm[(t * hc + s) * n_embd..][..n_embd];
                dst.copy_from_slice(&qs.hc_res[(t * hc + s) * n_embd..][..n_embd]);
                rms_norm_inplace(dst, &norm_w[s * n_embd..][..n_embd], eps);
            }
        }
        prepared.prepare(
            &qs.hc_norm[..n_tokens * hc_dim],
            n_tokens,
            hc_dim,
            down.needs_q8_0_activation(),
            down.uses_q8_k(),
        )?;
        prepared.matmul(
            down,
            &qs.hc_norm[..n_tokens * hc_dim],
            &mut qs.hc_down[..n_tokens * low_rank],
            pool,
        )?;
        for t in 0..n_tokens {
            let mut lo = vec![0.0f32; low_rank];
            for j in 0..low_rank {
                lo[j] = qs.hc_down[t * low_rank + j] / hc as f32;
            }
            silu_inplace(&mut lo);
            let gate = up.matmul(&lo);
            for s in 0..hc {
                for e in 0..n_embd {
                    let gate_v = gate[s * n_embd + e];
                    let sig = 1.0 / (1.0 + (-gate_v).exp());
                    mixed[t * n_embd + e] += qs.hc_norm[(t * hc + s) * n_embd + e] * sig;
                }
            }
            for value in mixed[t * n_embd..(t + 1) * n_embd].iter_mut() {
                *value /= hc as f32;
            }
            if let Some(w) = inject_w {
                let row = &qs.hc_norm[t * hc_dim..(t + 1) * hc_dim];
                let extra = w.matmul(row);
                for s in 0..hc {
                    inject[t * hc + s] += extra[s] / hc as f32;
                }
            }
        }
    }
    Ok((mixed, inject))
}

/// Add the block output to every residual stream, scaled by
/// 2 * sigmoid(injection).
fn hc_combine(
    res: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    n_tokens: usize,
    hc: usize,
    n_embd: usize,
) {
    for t in 0..n_tokens {
        for s in 0..hc {
            let w = 2.0 / (1.0 + (-inject[t * hc + s]).exp());
            for e in 0..n_embd {
                res[(t * hc + s) * n_embd + e] += block_out[t * n_embd + e] * w;
            }
        }
    }
}
