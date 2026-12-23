use super::VulkanContext;

impl VulkanContext {
    pub(crate) fn available_device_bytes(&self, reclaimable: u64) -> u64 {
        let total = self.device_heap_bytes();
        let live = self.compute_stats().live_allocation_bytes;
        total
            .saturating_sub(live.saturating_sub(reclaimable))
            .saturating_mul(3)
            / 4
    }
}
