//! PaddleOCR's dense decoder in a device arena. Cache slots count input rows
//! while rotary coefficients come from the checkpoint's three position axes.
use super::{
    rope_frequencies, text_rope, HeadReadback, DIM, EPS, HEADS, KV_HEADS, LAYERS, MLP, ROPE_THETA,
    VOCAB, WIDTH,
};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::vulkan::dense::{
    DenseLayer, DenseOutput, DenseShape, DenseVulkanSession, DenseWeight, DenseWeights,
};
use crate::vulkan::ops::{AttentionMode, RopeLayout};
use crate::vulkan::{VulkanContext, VulkanError};

pub(super) const PREFILL_ROWS: usize = 128;

pub(super) struct Decoder {
    session: DenseVulkanSession,
    policy: ComputePolicy,
    frequencies: [f32; DIM / 2],
    coefficients: Vec<f32>,
    max_rows: usize,
    capacity: usize,
    position: usize,
}

impl Decoder {
    pub(super) fn validate(
        model: &super::Decoder<'_>,
        context: &VulkanContext,
    ) -> Result<(), String> {
        let weights = weights(model).map_err(|err| err.to_string())?;
        DenseVulkanSession::validate_f32_resident(&shape(), &weights, context)
            .map_err(|err| err.to_string())
    }

    pub(super) fn new(
        model: &super::Decoder<'_>,
        context: &'static VulkanContext,
        policy: ComputePolicy,
        total: usize,
    ) -> Result<Self, String> {
        let max_rows = total.min(PREFILL_ROWS);
        let weights = weights(model).map_err(|err| err.to_string())?;
        let session =
            DenseVulkanSession::new_f32_resident(shape(), &weights, total, max_rows, context, true)
                .map_err(|error| format!("PaddleOCR-VL Vulkan decoder: {error}"))?;
        Ok(Self {
            session,
            policy,
            frequencies: rope_frequencies(),
            coefficients: Vec::with_capacity(max_rows * DIM),
            max_rows,
            capacity: total,
            position: 0,
        })
    }

    /// A fresh request only sees cache slots it has written itself.
    pub(super) fn reset_if_fits(&mut self, total: usize) -> bool {
        if total > self.capacity {
            return false;
        }
        self.session.reset();
        self.position = 0;
        true
    }

    pub(super) fn cache_geometry(&self) -> (usize, &'static str) {
        let layout = if self.session.has_external_kv() {
            "per_layer"
        } else {
            "arena"
        };
        (self.capacity, layout)
    }

    #[cfg(test)]
    pub(super) fn fail_after_row(&mut self, row: usize) {
        self.session.fail_after_row = Some(row);
    }

    pub(super) fn forward(
        &mut self,
        hidden: &[f32],
        positions: &[[usize; 3]],
        compact_top1: bool,
    ) -> Result<HeadReadback, String> {
        let phase = if self.position == 0 {
            "prefill"
        } else {
            "decode"
        };
        let chunks = positions.len().div_ceil(self.max_rows);
        for (index, (position_block, hidden_block)) in positions
            .chunks(self.max_rows)
            .zip(hidden.chunks(self.max_rows * WIDTH))
            .enumerate()
        {
            let rows = position_block.len();
            let output = if index + 1 != chunks {
                DenseOutput::None
            } else if compact_top1 {
                DenseOutput::Top1
            } else {
                DenseOutput::Logits
            };
            self.coefficients.clear();
            for &position in position_block {
                let (cos, sin) = text_rope(position, &self.frequencies);
                self.coefficients.extend(cos);
                self.coefficients.extend(sin);
            }
            let started = std::env::var_os("RMI_COMPUTE_TRACE")
                .is_some()
                .then(std::time::Instant::now);
            let result = self
                .session
                .forward_resident_chunk(
                    hidden_block,
                    self.position,
                    &self.coefficients,
                    rows,
                    output,
                )
                .map_err(|error| {
                    format!(
                        "PaddleOCR-VL Vulkan decoder at row {}: {error}",
                        self.position
                    )
                })?;
            // Report the payload returned by the device, including no readback
            // on intermediate prefill chunks.
            let (head, readback, readback_bytes) = if let Some(id) = result.top1 {
                (Some(HeadReadback::Top1(id)), "top1", size_of::<f32>())
            } else if !result.logits.is_empty() {
                (
                    Some(HeadReadback::Logits(result.logits.to_vec())),
                    "logits",
                    size_of_val(result.logits),
                )
            } else {
                (None, "none", 0)
            };
            let submissions = result.submissions;
            self.session.commit_token();
            self.position += rows;
            if let Some(started) = started {
                let elapsed_us = started.elapsed().as_micros();
                self.policy
                    .trace("paddleocr_vl.decoder", UsedBackend::Vulkan, rows);
                eprintln!(
                    "paddleocr_vl.decoder phase={phase} rows={rows} submissions={submissions} elapsed_us={elapsed_us} readback={readback} readback_bytes={readback_bytes}"
                );
            }
            if let Some(head) = head {
                return Ok(head);
            }
        }
        Err("PaddleOCR-VL Vulkan decoder did not return a head result".into())
    }
}

fn shape() -> DenseShape {
    DenseShape {
        n_embd: WIDTH,
        n_ff: MLP,
        n_layer: LAYERS,
        n_physical_layer: LAYERS,
        loop_final_norm: false,
        n_head: HEADS,
        n_head_kv: KV_HEADS,
        n_embd_head_k: DIM,
        n_embd_head_v: DIM,
        eps: EPS,
        has_qk_norm: false,
        vocab: VOCAB,
        freq_base: ROPE_THETA,
        rope_layout: RopeLayout::Neox,
        rope_mrope_sections: None,
        n_deepstack_layers: 0,
        approximate_silu_multiline: true,
        attention_mode: AttentionMode::F32Kv,
        compensated_rms_norm: false,
        // The F32 KV attention keeps the compensated sums. The CPU's
        // order is the one the oracle does not need here, and the
        // compensated sums are the more accurate ones.
        f32_kv_cpu_reductions: false,
    }
}

fn weights<'a>(model: &'a super::Decoder<'_>) -> Result<DenseWeights<'a>, VulkanError> {
    let weight = DenseWeight::from_linear;
    let layers = model
        .layers
        .iter()
        .map(|layer| {
            Ok(DenseLayer {
                attn_norm: &layer.attention_norm,
                ffn_norm: &layer.ffn_norm,
                q_norm: None,
                k_norm: None,
                wq: weight(&layer.qkv[0])?,
                wk: weight(&layer.qkv[1])?,
                wv: weight(&layer.qkv[2])?,
                wo: weight(&layer.out)?,
                w_gate: weight(&layer.gate_up[0])?,
                w_up: weight(&layer.gate_up[1])?,
                w_down: weight(&layer.down)?,
            })
        })
        .collect::<Result<_, VulkanError>>()?;
    Ok(DenseWeights {
        layers,
        output_norm: &model.final_norm,
        output: weight(&model.head)?,
        weight_only_projections: true,
    })
}
