//! A bounded working set for integrated GPUs. Keep the router's original IDs
//! as sparse offsets so all existing expert kernels, including the grouped
//! kernels, can consume a layer without remapping token ranks.

use super::{region, ArenaRegion, Qwen3Ops, TokenCommands, VulkanContext, VulkanError};
use crate::vulkan::file_weights::WeightRange;

pub(crate) struct ExpertWindow {
    matrices: [ArenaRegion; 3],
    ids: Vec<f32>,
    selected: Vec<bool>,
}

impl ExpertWindow {
    pub(crate) fn new(
        context: &VulkanContext,
        cursor: &mut usize,
        capacities: [usize; 3],
        experts: usize,
        assignments: usize,
    ) -> Result<Self, VulkanError> {
        let alignment = context.limits.min_storage_buffer_offset_alignment.max(1) as usize;
        let mut reserve = |size: usize| {
            *cursor = cursor
                .checked_next_multiple_of(alignment)
                .ok_or(VulkanError::OutOfMemory)?;
            // A final packed load may read the surrounding word.
            region(
                cursor,
                size.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3,
            )
        };
        let [gate, up, down] = capacities;
        Ok(Self {
            matrices: [reserve(gate)?, reserve(up)?, reserve(down)?],
            ids: vec![0.0; assignments],
            selected: vec![false; experts],
        })
    }

    pub(crate) fn ranges(&self, ops: &Qwen3Ops<'_>) -> Result<[WeightRange; 3], VulkanError> {
        if ops.staging.is_some() || ops.arena.mapped.is_null() {
            return Err(VulkanError::UnsupportedShape(
                "expert window requires a host-mapped arena".into(),
            ));
        }
        Ok(self
            .matrices
            .map(|r| (ops.arena, r.offset as u64, r.size as u64)))
    }

    /// The fence both publishes the new selection and retires all pending
    /// users of the previous layer's window. The next queue submission
    /// publishes the flushed host writes to the expert shaders.
    ///
    /// `ids` is the router's selection region, read back as it sits in the
    /// arena. **Every element is a bit pattern, not a number**: the routers
    /// write the expert id with `floatBitsToUint(id)`, and the expert shaders
    /// read it back as `arena.data[expert_ids…]` — the same uint the host
    /// recovers with `to_bits()`. Writing `float(id)` instead puts
    /// `0x41100000` where `4` was expected, and the selection is then
    /// out of range.
    ///
    /// `storage` holds the layer's experts back to back, expert 0 first, and
    /// every expert the same number of bytes. Expert `i` lands at
    /// `i * stride` in the window, which is the address the expert shaders
    /// compute from the same id (`chosen * rows`).
    pub(crate) fn stage(
        &mut self,
        mut commands: &mut TokenCommands<'_>,
        ops: &Qwen3Ops<'_>,
        ids: ArenaRegion,
        assignments: usize,
        storage: [&[u8]; 3],
    ) -> Result<(), VulkanError> {
        let selected = self.ids.get_mut(..assignments).ok_or_else(|| {
            VulkanError::UnsupportedShape("expert window selection exceeds capacity".into())
        })?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_reopen()?;
        commands.read_f32_region(ops, ids, selected)?;
        mark_selected(&mut self.selected, selected)?;
        for (matrix, bytes) in self.matrices.into_iter().zip(storage) {
            if bytes.is_empty()
                || bytes.len() > matrix.size
                || !bytes.len().is_multiple_of(self.selected.len())
            {
                return Err(VulkanError::UnsupportedShape(
                    "invalid expert window matrix".into(),
                ));
            }
            let stride = bytes.len() / self.selected.len();
            let mut i = 0;
            while i < self.selected.len() {
                if !self.selected[i] {
                    i += 1;
                    continue;
                }
                // Copy contiguous runs together and never copy a shared expert twice.
                let first = i * stride;
                while i < self.selected.len() && self.selected[i] {
                    i += 1;
                }
                ops.write_mapped_bytes(matrix.shifted(first), &bytes[first..i * stride])?;
            }
        }
        Ok(())
    }
}

/// Mark the experts the router picked.
///
/// `ids` holds one expert id per assignment, each as a **bit pattern**:
/// `f32::from_bits(id)`, which is what the routers write with
/// `floatBitsToUint(id)` and what the host reads back from the arena. A
/// plain `f32` value would decode to a huge index and be refused.
fn mark_selected(mask: &mut [bool], ids: &[f32]) -> Result<(), VulkanError> {
    if ids.is_empty() {
        return Err(VulkanError::UnsupportedShape(
            "empty expert selection".into(),
        ));
    }
    mask.fill(false);
    for id in ids {
        let entry = mask.get_mut(id.to_bits() as usize).ok_or_else(|| {
            VulkanError::InitFailed("out-of-range ID in device expert selection".into())
        })?;
        *entry = true;
    }
    Ok(())
}

#[test]
fn expert_window_marks_unique_ids_and_forgets_previous_layer() {
    let mut mask = [false; 5];
    mark_selected(&mut mask, &[4, 0, 1, 4, 1].map(f32::from_bits)).unwrap();
    assert_eq!(mask, [true, true, false, false, true]);
    mark_selected(&mut mask, &[2, 3].map(f32::from_bits)).unwrap();
    assert_eq!(mask, [false, false, true, true, false]);
    assert!(mark_selected(&mut mask, &[f32::from_bits(5)]).is_err());
    assert!(mark_selected(&mut mask, &[]).is_err());
}
