//! Size a reusable weight cache against the heap that will own it.
use super::{vk, Ordering, VulkanContext};

impl VulkanContext {
    /// Match alloc_device_buffer on discrete GPUs and alloc_persistently_mapped
    /// on integrated GPUs. A small device-local heap on an iGPU need not be
    /// the heap that supplies its mapped buffers.
    fn weight_heap(&self) -> Option<usize> {
        use vk::MemoryPropertyFlags as Flags;
        let mask = self.storage_memory_types.get().copied().unwrap_or(u32::MAX);
        let ty = if self.is_discrete() {
            self.find_memory_type(mask, Flags::DEVICE_LOCAL)
        } else {
            let mapped = Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
            self.find_memory_type(mask, mapped | Flags::HOST_CACHED)
                .or_else(|| self.find_memory_type(mask, mapped))
        }?;
        Some(self.memory_properties.memory_types[ty as usize].heap_index as usize)
    }

    /// Requery usage at a fence boundary. Reclaimable bytes are pinned
    /// matrices owned by the caller, excluding its live activation arena.
    pub(crate) fn available_device_bytes(&self, reclaimable: u64) -> u64 {
        let Some(heap) = self.weight_heap() else {
            return 0;
        };
        let size = self.memory_properties.memory_heaps[heap].size;
        let live = self.counters.live_heap_bytes[heap].load(Ordering::Relaxed);
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        if self.memory_budget {
            let mut props = vk::PhysicalDeviceMemoryProperties2::builder().push_next(&mut budget);
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self._physical_device, &mut props);
            }
        }
        available(
            size,
            budget.heap_budget[heap],
            budget.heap_usage[heap],
            live,
            reclaimable,
        )
    }
}

fn available(size: u64, budget: u64, usage: u64, live: u64, reclaimable: u64) -> u64 {
    // Leave a share for other clients if VK_EXT_memory_budget is unavailable.
    // Driver usage can lag allocations. Count at least our own live buffers.
    let capacity = if budget == 0 {
        size - size / 4
    } else {
        size.min(budget)
    };
    let other = usage.max(live).saturating_sub(reclaimable.min(live));
    capacity.saturating_sub(other)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_shrinks_even_when_other_allocations_exceed_free_memory() {
        // An 8-unit cache plus 2 units of scratch under a new 6-unit budget.
        // Computing saturating remaining space first would allow all 8.
        assert_eq!(available(32, 6, 10, 10, 8), 4);
        assert_eq!(available(32, 6, 16, 10, 8), 0);
        assert_eq!(available(32, 28, 0, 10, 8), 26);
        assert_eq!(available(32, 0, 0, 10, 8), 22);
        assert_eq!(available(96, 120, 22, 8, 8), 82);
    }
}
