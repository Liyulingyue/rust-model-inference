//! ACE-Music-V1-Flash: the looped language model stage.
//!
//! The release ships five components in one package: a looped Qwen3.5-2B
//! language model, the loop's injection parameters, a flow-matching DiT, a
//! spectrogram decoder and a DSpark draft model.  This module owns the
//! package's contract, the loop's execution plan and the boundary operation
//! the upstream calls `inject`.
//!
//! The contract and the gaps are written down in `docs/develop/ACE_MUSIC.md`;
//! the pinned reference is `tools/oracle/ace_music`.

use std::sync::Arc;

use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
use crate::models::qwen35::trunk::Qwen35Config;

pub mod capture_tests;
pub mod conditions;
pub mod conditions_tests;
pub mod decoder;
pub mod decoder_tests;
pub mod dit;
pub mod dit_flow;
pub mod dit_tower;
pub mod drafter;
pub mod drafter_tests;
pub mod noise;
pub mod pipeline;
pub mod pipeline_tests;
pub mod plan;
pub mod sampler;
pub mod session;
pub mod speculative;
pub mod stages;
pub mod state;
pub mod timeline;

pub const ARCH: &str = "ace_music";

/// The gated-delta-net's q/k normalization, the way the upstream's runtime
/// computes it.
///
/// The upstream runs the Qwen3.5 layers through Transformers, whose `l2norm`
/// is `x * rsqrt(sum(x^2) + eps)` -- the epsilon is **added** to the sum of
/// squares. The shared trunk's default follows llama.cpp's `ggml_l2_norm`,
/// whose epsilon **floors** the norm (`1 / max(sqrt(sum), eps)`) instead.
///
/// The two formulas differ by `eps / (2 * sum)` relative. That is small for
/// the language model's q/k norms and large for the diffusion transformer's
/// text towers, whose norms are an order of magnitude smaller: measured on
/// the DiT's prompt tower, the difference was 2.5 x 10^-6 on the gated
/// delta net's output and 2 x 10^-5 on the layer's branch -- against
/// 1.1 x 10^-8 with this formula.
pub fn upstream_l2_norm(values: &mut [f32], eps: f32) {
    let mut sum = 0.0f64;
    for value in values.iter() {
        sum += f64::from(value * value);
    }
    let scale = 1.0f32 / ((sum as f32) + eps).sqrt();
    for value in values.iter_mut() {
        *value *= scale;
    }
}

/// The language model's namespace inside the package.
pub const LM_PREFIX: &str = "lm.";

/// The loop's namespace inside the package.
pub const LOOP_PREFIX: &str = "loop.";

/// The injection kinds the release ships.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Injection {
    /// `orthoinj`: the retained state's component along the write is removed.
    Orthogonal,
    /// The retained state is simply added to the write.
    Additive,
}

impl Injection {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "orthoinj" => Ok(Self::Orthogonal),
            "additive" => Ok(Self::Additive),
            other => Err(format!("Unsupported ACE-Music loop injection: {other}")),
        }
    }
}

/// The execution plan of the loop: which physical layer each logical visit
/// runs.
///
/// The upstream expands the physical stack into
/// `0..prelude + (prelude..prelude+core) x depth + (prelude+core..physical)`.
/// The release ships depth 2 over a 24-layer stack, so one generation runs 32
/// logical visits over 24 physical layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopPlan {
    pub depth: usize,
    pub prelude: usize,
    pub core: usize,
    pub coda: usize,
    /// The physical layer of every logical visit.
    pub visits: Vec<usize>,
}

impl LoopPlan {
    pub fn build(
        physical: usize,
        depth: usize,
        prelude: usize,
        core: usize,
        coda: usize,
    ) -> Result<Self, String> {
        if depth == 0 {
            return Err("The ACE-Music loop needs at least one core visit".into());
        }
        if prelude + core + coda != physical {
            return Err(format!(
                "ACE-Music loop layout {prelude}+{core}+{coda} does not cover the {physical}-layer stack"
            ));
        }
        let core_start = prelude;
        let core_end = prelude + core;
        let mut visits = Vec::with_capacity(prelude + core * depth + coda);
        visits.extend(0..prelude);
        for _ in 0..depth {
            visits.extend(core_start..core_end);
        }
        visits.extend(core_end..physical);
        Ok(Self {
            depth,
            prelude,
            core,
            coda,
            visits,
        })
    }

    /// The number of logical visits.
    pub fn len(&self) -> usize {
        self.visits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.visits.is_empty()
    }

    /// Whether a physical layer belongs to the looped core.
    pub fn is_core(&self, physical: usize) -> bool {
        physical >= self.prelude && physical < self.prelude + self.core
    }

    /// The logical visit that runs a physical layer for the first time. The
    /// upstream keeps one weight set per physical layer and one cache slot
    /// per logical visit.
    pub fn first_occurrence(&self, physical: usize) -> Option<usize> {
        self.visits.iter().position(|&layer| layer == physical)
    }

    /// The visits that start a core block: the first visit of every pass
    /// over the core, which is where the upstream runs the boundary
    /// operation. There are `depth` of them.
    pub fn core_starts(&self) -> Vec<usize> {
        (self.prelude..self.prelude + self.core * self.depth)
            .step_by(self.core)
            .collect()
    }
}

/// The boundary operation between two core visits.
///
/// This is the upstream `loop_boundary.inject`, transcribed exactly:
///
/// ```python
/// retained = state * decay
/// coefficient = (retained * write).sum(-1, keepdim=True) / (
///     (write * write).sum(-1, keepdim=True) + epsilon)
/// retained = (retained - coefficient * write).to(state.dtype)
/// return retained + write
/// ```
///
/// `state` and `write` hold one row per token, `decay` is the per-channel
/// decay vector.  With `epsilon` set to `None` the orthogonal step is
/// skipped, which is the release's additive injection.
pub fn inject(
    state: &mut [f32],
    write: &[f32],
    decay: &[f32],
    epsilon: Option<f32>,
) -> Result<(), String> {
    let width = decay.len();
    if width == 0 {
        return Err("The ACE-Music injection needs a decay vector".into());
    }
    if state.len() != write.len() || state.len() % width != 0 {
        return Err(format!(
            "The ACE-Music injection got {} state values and {} write values for a width of {width}",
            state.len(),
            write.len()
        ));
    }
    let rows = state.len() / width;
    for row in 0..rows {
        let slice = &mut state[row * width..(row + 1) * width];
        let anchor = &write[row * width..(row + 1) * width];
        for (value, &factor) in slice.iter_mut().zip(decay.iter()) {
            *value *= factor;
        }
        if let Some(epsilon) = epsilon {
            let mut dot = 0.0f32;
            let mut squared = 0.0f32;
            for (value, &anchor_value) in slice.iter().zip(anchor.iter()) {
                dot += value * anchor_value;
                squared += anchor_value * anchor_value;
            }
            let coefficient = dot / (squared + epsilon);
            for (value, &anchor_value) in slice.iter_mut().zip(anchor.iter()) {
                *value -= coefficient * anchor_value;
            }
        }
        for (value, &anchor_value) in slice.iter_mut().zip(anchor.iter()) {
            *value += anchor_value;
        }
    }
    Ok(())
}

/// The package's contract: the language model's trunk configuration, the
/// loop's plan and the vocabulary rules the stages follow.
#[derive(Debug, Clone)]
pub struct AceMusicConfig {
    pub trunk: Qwen35Config,
    pub plan: LoopPlan,
    pub injection: Injection,
    pub ortho_eps: f32,
    /// The seed of the initial recurrent state table.
    pub state_seed: u64,
    /// The first music token of the LM vocabulary.
    pub music_token_first: u32,
    /// The last music token of the LM vocabulary.
    pub music_token_last: u32,
    /// The first id outside the text vocabulary: the end-of-text id.
    ///
    /// The upstream's `abc` stage may only emit ids below it.
    pub text_limit: u32,
}

impl AceMusicConfig {
    pub fn from_source(source: &dyn TensorSource) -> Result<Self, String> {
        let arch = source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val);
        if arch != Some(ARCH) {
            return Err(format!(
                "AceMusicConfig requires {ARCH} architecture, got {arch:?}"
            ));
        }
        let get_u64 = |key: &str| -> Result<u64, String> {
            source
                .metadata(&format!("{ARCH}.{key}"))
                .and_then(MetaValue::to_u64)
                .ok_or_else(|| format!("Missing or invalid {ARCH}.{key}"))
        };
        let get_f64 = |key: &str| -> Result<f64, String> {
            source
                .metadata(&format!("{ARCH}.{key}"))
                .and_then(MetaValue::to_f64)
                .ok_or_else(|| format!("Missing or invalid {ARCH}.{key}"))
        };
        let get_str = |key: &str| -> Result<String, String> {
            source
                .metadata(&format!("{ARCH}.{key}"))
                .and_then(MetaValue::to_string_val)
                .map(|value| value.to_owned())
                .ok_or_else(|| format!("Missing or invalid {ARCH}.{key}"))
        };

        let trunk = Qwen35Config::from_source_for_arch(source, ARCH)?;
        let depth = get_u64("loop.depth")? as usize;
        let prelude = get_u64("loop.prelude")? as usize;
        let core = get_u64("loop.core")? as usize;
        let coda = get_u64("loop.coda")? as usize;
        let plan = LoopPlan::build(trunk.n_layer_impl(), depth, prelude, core, coda)?;
        let injection = Injection::parse(&get_str("loop.injection")?)?;
        let ortho_eps = get_f64("loop.ortho_eps")? as f32;
        let state_seed = get_u64("loop.state_seed")?;
        let music_token_first = u32::try_from(get_u64("music_token_first")?)
            .map_err(|_| "ace_music.music_token_first does not fit u32")?;
        let music_token_last = u32::try_from(get_u64("music_token_last")?)
            .map_err(|_| "ace_music.music_token_last does not fit u32")?;
        if music_token_first >= music_token_last {
            return Err("The ACE-Music music token block is empty".into());
        }
        // The text vocabulary ends at the end-of-text id, which the tokenizer
        // metadata carries.
        let text_limit = source
            .metadata("tokenizer.ggml.eos_token_id")
            .and_then(MetaValue::to_u64)
            .ok_or_else(|| "Missing or invalid tokenizer.ggml.eos_token_id".to_string())?
            as u32;
        Ok(Self {
            trunk,
            plan,
            injection,
            ortho_eps,
            state_seed,
            music_token_first,
            music_token_last,
            text_limit,
        })
    }

    /// Whether a token id belongs to the music block.
    pub fn is_music_token(&self, id: u32) -> bool {
        id >= self.music_token_first && id <= self.music_token_last
    }
}

/// A view of the package that presents the language model's namespace under
/// the Qwen3.5 trunk's own names.
///
/// The trunk looks for `blk.{n}.attn_q.weight`; the package stores the same
/// weights under `lm.blk.{n}.attn_q.weight`.
pub struct LmPrefixSource {
    inner: Arc<dyn TensorSource>,
}

impl LmPrefixSource {
    pub fn new(inner: Arc<dyn TensorSource>) -> Self {
        Self { inner }
    }
}

impl TensorSource for LmPrefixSource {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.inner.metadata(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.inner.tensor_info(&format!("{LM_PREFIX}{name}"))
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.inner.tensor_slice(&format!("{LM_PREFIX}{name}"))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "dit_tests.rs"]
mod dit_tests;

#[cfg(test)]
#[path = "language_tests.rs"]
mod language_tests;

#[cfg(all(test, feature = "vulkan"))]
#[path = "device_probe_tests.rs"]
mod device_probe_tests;

#[cfg(all(test, feature = "vulkan"))]
#[path = "device_tests.rs"]
mod device_tests;
