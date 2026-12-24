//! The device path for the Qwen-Drive planning head.
//!
//! The planner is a flow-matching expert: every step pushes the trajectory
//! through the same 32 layers, and each layer attends over the scene KV the
//! VLM left behind **plus** the planner's own tokens. The key set is
//! therefore the joint of two sequences, the mask is full (every query sees
//! every key), and the scale is the usual `1 / sqrt(head_dim)` -- the CPU
//! kernel reaches it by scaling the query and the key each, the device
//! kernel scales the dot product once, so the caller hands over the squared
//! scale.
//!
//! The attention is the planner's dominant cost on the host: the scene KV
//! holds thousands of tokens, and the scalar kernel walks them for every
//! query and every head. The device takes that walk.

use crate::ops::nn::AttentionSpec;
use crate::vulkan::ops::AttentionRuntime;
use crate::vulkan::{VulkanContext, VulkanError};
use std::sync::Mutex;

/// The planning head's attention on the device.
pub(crate) struct PlannerAttention {
    runtime: Mutex<AttentionRuntime>,
    spec: AttentionSpec,
}

impl PlannerAttention {
    /// Build the runtime for one geometry.
    ///
    /// `key_tokens` is the size of the joint key set (the scene KV plus the
    /// planner's own tokens); the arena holds it once, and every layer and
    /// every step reuses it.
    pub(crate) fn new(
        context: &'static VulkanContext,
        query_tokens: usize,
        key_tokens: usize,
        query_heads: usize,
        key_value_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<Self, VulkanError> {
        let query_len = query_tokens
            .checked_mul(query_heads)
            .and_then(|value| value.checked_mul(head_dim))
            .ok_or_else(|| VulkanError::UnsupportedShape("planner query size overflow".into()))?;
        let key_len = key_tokens
            .checked_mul(key_value_heads)
            .and_then(|value| value.checked_mul(head_dim))
            .ok_or_else(|| VulkanError::UnsupportedShape("planner key size overflow".into()))?;
        let runtime = AttentionRuntime::new(context, (query_len, key_len))?;
        Ok(Self {
            runtime: Mutex::new(runtime),
            spec: AttentionSpec {
                query_tokens,
                key_tokens,
                query_heads,
                key_value_heads,
                head_dim,
                causal: false,
                scale,
            },
        })
    }

    /// Whether this runtime can take the given geometry.
    pub(crate) fn accepts(&self, query_tokens: usize, key_tokens: usize) -> bool {
        self.spec.query_tokens == query_tokens && self.spec.key_tokens == key_tokens
    }

    /// Run the attention.
    ///
    /// The tensors are the usual ones: the query is
    /// `[query_tokens, query_heads, head_dim]` and the keys and values are
    /// `[key_tokens, key_value_heads, head_dim]`.
    pub(crate) fn forward(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        output: &mut [f32],
    ) -> Result<(), VulkanError> {
        let mut runtime = self
            .runtime
            .lock()
            .map_err(|_| VulkanError::InitFailed("planner attention runtime poisoned".into()))?;
        runtime.forward(query, key, value, output, self.spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The device attention and the scalar kernel have to agree.
    ///
    /// The planner's key set is the joint of the scene KV and its own
    /// tokens, so the test uses a key set that is longer than the query and
    /// a GQA ratio above one -- the case the online kernel has to handle.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn planner_attention_matches_the_scalar_kernel() {
        const QUERY_TOKENS: usize = 3;
        const KEY_TOKENS: usize = 9;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const DIM: usize = 64;
        let context = crate::vulkan::leaked_test_context();
        let values = |count: usize, seed: usize| -> Vec<f32> {
            (0..count)
                .map(|index| ((index * seed % 251) as f32 - 125.0) / 125.0)
                .collect()
        };
        let query = values(QUERY_TOKENS * HEADS * DIM, 7);
        let key = values(KEY_TOKENS * KV_HEADS * DIM, 13);
        let value = values(KEY_TOKENS * KV_HEADS * DIM, 29);
        let scale = 1.0 / (DIM as f32).sqrt().sqrt();
        let mut device_output = vec![0.0; query.len()];
        let attention = PlannerAttention::new(
            context,
            QUERY_TOKENS,
            KEY_TOKENS,
            HEADS,
            KV_HEADS,
            DIM,
            scale * scale,
        )
        .expect("the device takes this geometry");
        attention
            .forward(&query, &key, &value, &mut device_output)
            .expect("the device runs the attention");
        let cpu_output = crate::models::qwen_drive::planning::planner_attention_for_test(
            &query,
            &key,
            &value,
            QUERY_TOKENS,
            KEY_TOKENS,
            HEADS,
            KV_HEADS,
            DIM,
        );
        let mut worst = 0.0f32;
        for (device, cpu) in device_output.iter().zip(cpu_output.iter()) {
            worst = worst.max((device - cpu).abs());
        }
        assert!(worst < 1e-4, "device attention differs by {worst}");
    }
}
