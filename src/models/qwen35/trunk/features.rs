//! Multi-layer feature extraction.
//!
//! The decoder hands back the normalized final hidden state. Some consumers
//! need an intermediate representation instead: P-JiT reads the *raw* block
//! 7/15/27 outputs of Qwen3.5-4B and concatenates them into a 7680-wide
//! caption feature.
//!
//! This module owns that capture, on the device when there is one and on the
//! CPU otherwise, so both paths hand back the same values: the residual
//! stream after a given number of blocks, before any output norm.

use super::scratch::Qwen35Scratchpad;
use super::weights::Qwen35Model;
use crate::core::scratchpad::KvCache;
use crate::core::thread_pool::ComputePool;
#[cfg(feature = "vulkan")]
use crate::vulkan::qwen35::Qwen35VulkanSession;

/// The residual stream after a number of blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerFeature {
    /// The number of blocks that ran before the capture. `8` is the residual
    /// stream after the eighth block.
    pub blocks: usize,
    /// The captured values, `tokens * n_embd`, token-major.
    pub values: Vec<f32>,
}

/// The rows a device chunk runs at once.
///
/// The device keeps the activations of a chunk in one buffer, so the chunk
/// size decides how much of it the arena holds. 64 rows is the prefill
/// batch the text path uses.
const DEVICE_CHUNK_ROWS: usize = 64;

/// Extracts the residual stream at layer boundaries.
///
/// The device session holds the weights on the device, and building it
/// uploads them: a text encoder is gigabytes, so a caller that extracts
/// features for several prompts keeps one extractor and builds the session
/// once.
pub struct FeatureExtractor {
    /// The device session, once it has been built.
    #[cfg(feature = "vulkan")]
    session: Option<Qwen35VulkanSession>,
    /// The number of cached positions the device session was built for.
    #[cfg(feature = "vulkan")]
    session_capacity: usize,
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureExtractor {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "vulkan")]
            session: None,
            #[cfg(feature = "vulkan")]
            session_capacity: 0,
        }
    }

    /// Extract the residual stream after the given block counts.
    ///
    /// `capture_after` holds the number of blocks that ran, so `8` is the
    /// residual stream after the eighth block. The features come back in the
    /// order the counts were given.
    ///
    /// `capacity` is the number of cached positions the run needs; it has to
    /// cover the prompt. The device path falls back to the CPU when there is
    /// no device, when the device refuses the request, or when the run
    /// fails.
    pub fn extract(
        &mut self,
        model: &mut Qwen35Model<'_>,
        token_ids: &[u32],
        capture_after: &[usize],
        capacity: usize,
        pool: &ComputePool,
    ) -> Result<Vec<LayerFeature>, String> {
        if token_ids.is_empty() {
            return Err("the Qwen3.5 feature extraction needs at least one token".into());
        }
        if capture_after.is_empty() {
            return Err("the Qwen3.5 feature extraction needs a capture point".into());
        }
        let n_layer = model.config.n_layer_impl();
        for &blocks in capture_after {
            if blocks == 0 || blocks > n_layer {
                return Err(format!(
                    "the Qwen3.5 capture point {blocks} is outside the {n_layer} blocks"
                ));
            }
        }
        if capacity < token_ids.len() {
            return Err(format!(
                "the Qwen3.5 feature extraction needs a cache of {capacity} positions for {} tokens",
                token_ids.len()
            ));
        }
        let embeddings = model.embed_tokens(token_ids)?;

        #[cfg(feature = "vulkan")]
        {
            if let Some(context) = crate::ops::get_vulkan_context() {
                match self.extract_device(model, &embeddings, capture_after, capacity, context) {
                    Ok(features) => return Ok(features),
                    Err(error) => {
                        // A session that failed is not reused: the next call
                        // builds a fresh one instead of repeating the fault.
                        self.session = None;
                        self.session_capacity = 0;
                        // The strict policy asks for the device, so a device
                        // that cannot do the work is an error there and a
                        // fallback everywhere else.
                        if crate::compute::ComputePolicy::legacy()
                            == crate::compute::ComputePolicy::Vulkan
                        {
                            return Err(format!(
                                "the Qwen3.5 Vulkan session cannot extract the features: {error}"
                            ));
                        }
                        eprintln!(
                            "[GPU] Qwen3.5 multi-layer feature extraction failed: {error}. \
                             Falling back to the CPU."
                        );
                    }
                }
            }
        }

        self.extract_cpu(model, &embeddings, capture_after, capacity, pool)
    }

    /// The residual stream on the CPU.
    ///
    /// One pass over the whole stack captures every boundary: the residual
    /// stream after `n` blocks does not depend on the blocks above it, so
    /// the capture reads the same values a run truncated at `n` blocks
    /// would leave behind.
    fn extract_cpu(
        &self,
        model: &mut Qwen35Model<'_>,
        embeddings: &[f32],
        capture_after: &[usize],
        capacity: usize,
        pool: &ComputePool,
    ) -> Result<Vec<LayerFeature>, String> {
        // The fallback runs on the host, whatever the policy asks for.
        let _scope = crate::compute::ComputePolicy::Cpu.cpu_scope();
        let n_embd = model.config.n_embd;
        let n_layer = model.config.n_layer_impl();
        let tokens = embeddings.len() / n_embd;
        let mut scratch = Qwen35Scratchpad::new(&model.config, tokens);
        let mut kv = KvCache::new_f32(n_layer, capacity, model.config.n_embd_gqa());
        scratch.x.copy_from_slice(embeddings);

        // The capture happens at the top of a block's iteration, where the
        // residual stream is the block's input: the capture of block `n` is
        // the residual stream after `n` blocks. The stream after the last
        // block is only there once the pass is over.
        let mut capture_at = vec![None; n_layer + 1];
        let mut last_block = None;
        for (slot, &blocks) in capture_after.iter().enumerate() {
            if blocks == n_layer {
                last_block = Some(slot);
            } else {
                capture_at[blocks] = Some(slot);
            }
        }
        scratch.layer_capture_at = capture_at;
        scratch.layer_capture_active = true;
        scratch.layer_capture_hidden = vec![0.0f32; capture_after.len() * tokens * n_embd];

        let positions: Vec<[usize; 4]> = (0..tokens).map(|position| [position; 4]).collect();
        model.forward(tokens, &mut kv, &mut scratch, pool, &positions)?;

        let captured = scratch.layer_capture_hidden.clone();
        let mut features = Vec::with_capacity(capture_after.len());
        for (slot, &blocks) in capture_after.iter().enumerate() {
            let values = if Some(slot) == last_block {
                scratch.x[..tokens * n_embd].to_vec()
            } else {
                let at = slot * tokens * n_embd;
                captured[at..at + tokens * n_embd].to_vec()
            };
            features.push(LayerFeature {
                blocks,
                values,
            });
        }
        Ok(features)
    }

    /// The residual stream on the device.
    #[cfg(feature = "vulkan")]
    fn extract_device(
        &mut self,
        model: &Qwen35Model<'_>,
        embeddings: &[f32],
        capture_after: &[usize],
        capacity: usize,
        context: &'static crate::vulkan::VulkanContext,
    ) -> Result<Vec<LayerFeature>, String> {
        use crate::vulkan::VulkanError;

        let n_embd = model.config.n_embd;
        let tokens = embeddings.len() / n_embd;
        if self.session.is_none() || self.session_capacity < capacity {
            self.session = match Qwen35VulkanSession::try_new_rows(
                model,
                capacity,
                DEVICE_CHUNK_ROWS.min(capacity).max(1),
                context,
            )
            .map_err(|error| error.to_string())? {
                Some(session) => Some(session),
                None => {
                    return Err("the Qwen3.5 Vulkan session is not available on this device".into())
                }
            };
            self.session_capacity = capacity;
        }
        let session = self.session.as_mut().expect("checked above");
        // The session keeps the cache of the last run: the prompt starts at
        // position zero again.
        session.reset().map_err(|error| error.to_string())?;
        session
            .set_capture_after(capture_after)
            .map_err(|error: VulkanError| error.to_string())?;

        let max_rows = DEVICE_CHUNK_ROWS.min(tokens).max(1);
        let mut base = 0usize;
        while base < tokens {
            let rows = max_rows.min(tokens - base);
            let chunk = &embeddings[base * n_embd..(base + rows) * n_embd];
            let positions: Vec<[usize; 4]> = (base..base + rows)
                .map(|position| [position; 4])
                .collect();
            session
                .forward_chunk(chunk, base, &positions, rows)
                .map_err(|error| error.to_string())?;
            session.commit_token();
            base += rows;
        }

        let captured = session.take_captured();
        if captured.len() != capture_after.len() {
            return Err(format!(
                "the Qwen3.5 device captured {} of {} layers",
                captured.len(),
                capture_after.len()
            ));
        }
        let features = capture_after
            .iter()
            .copied()
            .zip(captured)
            .map(|(blocks, values)| LayerFeature { blocks, values })
            .collect();
        Ok(features)
    }
}
