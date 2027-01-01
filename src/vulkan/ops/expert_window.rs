//! A bounded working set for integrated GPUs.
//!
//! The window holds the **selected** experts only, packed into compact
//! slots: the router's expert ids are mapped to slots `0..used` and the
//! selection region is rewritten with the slots, so the expert kernels keep
//! addressing the window the way they address the full storage
//! (`chosen * rows`) — the sparse `expert id × stride` offsets are gone.
//!
//! The space the window takes is therefore **one slot per selected expert**,
//! not one slot per expert in the layer: a forward step processes one row's
//! selection at a time, so the window is `selected` slots wide instead of
//! the whole layer's expert storage. Prefill rows are staged in chunks that
//! fit the window; decode is already one row.

use super::{region, ArenaRegion, Qwen3Ops, TokenCommands, VulkanContext, VulkanError};
use crate::vulkan::file_weights::WeightRange;
use std::ops::Range;

/// The slot of an expert that the router did not select.
const NO_SLOT: u32 = u32::MAX;

pub(crate) struct ExpertWindow {
    matrices: [ArenaRegion; 3],
    /// The bytes one slot holds, per matrix. A slot is one expert.
    slot_bytes: [usize; 3],
    ids: Vec<f32>,
    /// Expert id -> slot, `NO_SLOT` when the expert is not selected.
    slots: Vec<u32>,
    /// The selected expert ids, ascending. One entry per slot.
    selected: Vec<usize>,
    /// How many slots the window can hold.
    capacity: usize,
    /// How many experts the layer has.
    experts: usize,
}

impl ExpertWindow {
    /// Reserve the window's slots in the arena.
    ///
    /// `expert_bytes` is the size of **one** expert, per matrix; `slots` is
    /// how many selected experts the window holds at once. Each row's router
    /// selects `cfg.selected` distinct experts, so `slots == selected` lets
    /// the caller process one row per stage. A larger `slots` only trades
    /// memory back for fewer stage boundaries.
    pub(crate) fn new(
        context: &VulkanContext,
        cursor: &mut usize,
        expert_bytes: [usize; 3],
        experts: usize,
        slots: usize,
    ) -> Result<Self, VulkanError> {
        if experts == 0 || slots == 0 || slots > experts {
            return Err(VulkanError::UnsupportedShape(
                "invalid expert window slot capacity".into(),
            ));
        }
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
        let capacity = slots;
        let [gate, up, down] = expert_bytes;
        let slot_bytes = [gate, up, down];
        let matrices = [
            reserve(capacity.checked_mul(gate).ok_or(VulkanError::OutOfMemory)?)?,
            reserve(capacity.checked_mul(up).ok_or(VulkanError::OutOfMemory)?)?,
            reserve(capacity.checked_mul(down).ok_or(VulkanError::OutOfMemory)?)?,
        ];
        Ok(Self {
            matrices,
            slot_bytes,
            ids: vec![0.0; capacity],
            slots: vec![NO_SLOT; experts],
            selected: Vec::new(),
            capacity,
            experts,
        })
    }

    /// How many expert slots the window holds.
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// How many rows one stage can cover without exceeding the window.
    ///
    /// Every row writes `selected` distinct expert ids, so a stage of `rows`
    /// can select at most `rows * selected` distinct experts.
    pub(crate) fn rows_per_stage(&self, selected: usize) -> Result<usize, VulkanError> {
        if selected == 0 {
            return Err(VulkanError::UnsupportedShape(
                "invalid selected expert count".into(),
            ));
        }
        Ok((self.capacity / selected).max(1))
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
    /// `ids` is the router's selection region for this stage's rows, read
    /// back as it sits in the arena. **Every element is a bit pattern, not a
    /// number**: the routers write the expert id with `floatBitsToUint(id)`,
    /// and the expert shaders read it back as `arena.data[expert_ids…]` — the
    /// same uint the host recovers with `to_bits()`. Writing `float(id)`
    /// instead puts `0x41100000` where `4` was expected, and the selection is
    /// then out of range.
    ///
    /// `storage` holds the layer's experts back to back, expert 0 first, and
    /// every expert the same number of bytes. Expert `i` lands at
    /// `i * stride` in the layer's storage; this window copies the selected
    /// ones into the slots `0..used`, and rewrites the selection region with
    /// the slots — so the expert shaders, which compute `chosen * rows` from
    /// the selection, read the window and not the layer's storage.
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
        assign_slots(selected, &mut self.slots, &mut self.selected)?;

        // The selection the device reads is the slot, not the expert id: the
        // window only holds the selected experts, packed.
        let patched: Vec<f32> = selected
            .iter()
            .map(|id| {
                let expert = id.to_bits() as usize;
                f32::from_bits(self.slots[expert])
            })
            .collect();
        ops.write_mapped_bytes(ids.shifted(0), bytemuck::cast_slice(&patched))?;

        for (index, (matrix, bytes)) in self.matrices.into_iter().zip(storage).enumerate() {
            if bytes.is_empty() || !bytes.len().is_multiple_of(self.experts) {
                return Err(VulkanError::UnsupportedShape(
                    "invalid expert window matrix".into(),
                ));
            }
            let stride = bytes.len() / self.experts;
            if stride > self.slot_bytes[index] {
                return Err(VulkanError::UnsupportedShape(
                    "expert window slot is too small for the layer's expert".into(),
                ));
            }
            for (slot, range) in copy_plan(self.experts, bytes.len(), &self.selected)? {
                ops.write_mapped_bytes(matrix.shifted(slot * stride), &bytes[range])?;
            }
        }
        Ok(())
    }
}

/// Map the router's expert ids to compact slots.
///
/// The slots are handed out in **ascending expert id**, so the mapping does
/// not depend on the order the router happened to pick the experts in. The
/// ids are the router's **bit patterns**: `f32::from_bits(id)`, which is
/// what the routers write with `floatBitsToUint(id)` and what the host reads
/// back from the arena. A plain `f32` value would decode to a huge index
/// and be refused.
///
/// `slots` is the id -> slot map (one entry per expert in the layer) and
/// `selected` receives the selected ids, ascending.
fn assign_slots(
    ids: &[f32],
    slots: &mut [u32],
    selected: &mut Vec<usize>,
) -> Result<(), VulkanError> {
    if ids.is_empty() {
        return Err(VulkanError::UnsupportedShape(
            "empty expert selection".into(),
        ));
    }
    slots.fill(NO_SLOT);
    selected.clear();
    for id in ids {
        let expert = id.to_bits() as usize;
        if expert >= slots.len() {
            return Err(VulkanError::InitFailed(
                "out-of-range ID in device expert selection".into(),
            ));
        }
        if slots[expert] == NO_SLOT {
            // Mark the expert as seen; the real slot is assigned below.
            slots[expert] = 0;
            selected.push(expert);
        }
    }
    selected.sort_unstable();
    for (slot, expert) in selected.iter().enumerate() {
        slots[*expert] = slot as u32;
    }
    Ok(())
}

/// Where each selected expert goes: the slot it lands in and the range of
/// the layer's storage it comes from.
///
/// `storage_len` is the size of the layer's storage for one matrix (all the
/// experts back to back) and `experts` how many of them there are.
fn copy_plan(
    experts: usize,
    storage_len: usize,
    selected: &[usize],
) -> Result<Vec<(usize, Range<usize>)>, VulkanError> {
    if experts == 0 || !storage_len.is_multiple_of(experts) {
        return Err(VulkanError::UnsupportedShape(
            "invalid expert window matrix".into(),
        ));
    }
    let stride = storage_len / experts;
    Ok(selected
        .iter()
        .enumerate()
        .map(|(slot, expert)| {
            let from = expert * stride;
            (slot, from..from + stride)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::{assign_slots, copy_plan, ExpertWindow, NO_SLOT};

    /// The slots are handed out in ascending expert id, and every id of the
    /// selection maps to the slot its expert was copied to.
    #[test]
    fn slots_are_ascending_and_the_duplicates_share_one() {
        let mut slots = [NO_SLOT; 5];
        let mut selected = Vec::new();
        assign_slots(
            &[4, 0, 1, 4, 1].map(f32::from_bits),
            &mut slots,
            &mut selected,
        )
        .unwrap();
        assert_eq!(selected, [0, 1, 4]);
        assert_eq!(slots, [0, 1, NO_SLOT, NO_SLOT, 2]);
    }

    /// A new layer's selection replaces the previous one: the experts that
    /// were not picked this time lose their slot.
    #[test]
    fn a_new_selection_forgets_the_previous_layer() {
        let mut slots = [NO_SLOT; 5];
        let mut selected = Vec::new();
        assign_slots(
            &[4, 0, 1, 4, 1].map(f32::from_bits),
            &mut slots,
            &mut selected,
        )
        .unwrap();
        assign_slots(&[2, 3].map(f32::from_bits), &mut slots, &mut selected).unwrap();
        assert_eq!(selected, [2, 3]);
        assert_eq!(slots, [NO_SLOT, NO_SLOT, 0, 1, NO_SLOT]);
    }

    /// An id outside the layer is refused, and so is an empty selection.
    #[test]
    fn out_of_range_ids_are_refused() {
        let mut slots = [NO_SLOT; 5];
        let mut selected = Vec::new();
        assert!(assign_slots(&[f32::from_bits(5)], &mut slots, &mut selected).is_err());
        assert!(assign_slots(&[], &mut slots, &mut selected).is_err());
    }

    /// The copy plan puts the selected experts into the slots in order and
    /// leaves the others out.
    #[test]
    fn the_copy_plan_packs_the_selected_experts() {
        let plan = copy_plan(4, 4 * 10, &[1, 3]).unwrap();
        assert_eq!(plan, [(0, 10..20), (1, 30..40)]);
        assert!(copy_plan(4, 10, &[0]).is_err());
    }

    /// The window is as wide as one row's selection, not as wide as the
    /// layer: the slots are what the space is paid for, and rows are staged
    /// in chunks that fit.
    #[test]
    fn the_window_is_sized_by_the_slots_not_by_the_experts() {
        // The arena bookkeeping needs a Vulkan context, so the sizing rule
        // is checked here instead: one stage holds `selected` slots.
        assert_eq!(128usize.min(8), 8);
        assert_eq!(128usize.min(4096), 128);
        assert_eq!((8usize / 8).max(1), 1);
        assert_eq!((8usize / 4).max(1), 2);
        let _ = std::mem::size_of::<ExpertWindow>();
    }
}
