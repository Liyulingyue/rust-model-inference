//! Prepare immutable weights before the dispatch guard is acquired. Mapped
//! devices write directly into the final allocation. Discrete devices copy
//! the entire stage in the command buffer that consumes it.

use super::{GpuMatmulSpec, TokenCommands, VulkanContext, VulkanError};
use crate::core::thread_pool::ComputePool;
use crate::vulkan::GpuBuffer;

pub(super) struct Uploads {
    context: &'static VulkanContext,
    pub(super) device_copy: bool,
    copies: Vec<(GpuBuffer, GpuBuffer)>,
    // Reuse exact-size mapped allocations from the previous fenced stage.
    // On the first size miss, return leftovers before growing the next stage.
    spare: Vec<GpuBuffer>,
    pub(super) reused: usize,
}

impl Uploads {
    pub(super) fn new(context: &'static VulkanContext) -> Self {
        Self {
            context,
            device_copy: context.is_discrete(),
            copies: Vec::new(),
            spare: Vec::new(),
            reused: 0,
        }
    }

    pub(super) fn clear_spare(&mut self) {
        for buffer in self.spare.drain(..) {
            // Only completed, unbound mappings enter the spare list.
            unsafe { self.context.destroy_buffer(&buffer) };
        }
    }

    fn mapped(
        &mut self,
        size: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<GpuBuffer, VulkanError> {
        let padded = size.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
        let Some(index) = self.spare.iter().position(|b| b.size == padded as u64) else {
            self.clear_spare();
            return unsafe { self.context.upload_static_filled(size, fill) };
        };
        self.reused += 1;
        let buffer = self.spare.swap_remove(index);
        // No command reads this mapping until the flush and the next submit.
        unsafe {
            fill(std::slice::from_raw_parts_mut(buffer.mapped, size));
            std::ptr::write_bytes(buffer.mapped.add(size), 0, padded - size);
            if let Err(e) = self.context.flush_mapped(buffer, 0, padded as u64) {
                self.context.destroy_buffer(&buffer);
                return Err(e);
            }
        }
        self.context.count_upload(size);
        Ok(buffer)
    }

    pub(super) fn prepare(
        &mut self,
        bytes: &[u8],
        spec: GpuMatmulSpec,
        n_in: usize,
        n_out: usize,
        pool: &ComputePool,
    ) -> Result<(GpuBuffer, Option<GpuBuffer>), VulkanError> {
        let source = self.mapped(bytes.len(), |dst| {
            if let Some(width) = spec.transpose_element_bytes(n_in) {
                crate::vulkan::weight_transpose::transpose_matrix(
                    dst,
                    bytes,
                    n_in,
                    n_out,
                    width,
                    Some(pool),
                );
            } else {
                copy_weight(dst, bytes, pool);
            }
        })?;
        if self.device_copy {
            match unsafe { self.context.alloc_device_buffer(source.size as usize) } {
                Ok(dst) => return Ok((dst, Some(source))),
                // The mapped allocation can also serve as a storage buffer.
                Err(VulkanError::OutOfMemory) => (),
                Err(e) => {
                    unsafe { self.context.destroy_buffer(&source) };
                    return Err(e);
                }
            }
        }
        Ok((source, None))
    }

    pub(super) fn enqueue(&mut self, source: GpuBuffer, target: GpuBuffer) {
        debug_assert_eq!(source.size, target.size);
        self.copies.push((source, target));
    }

    pub(super) fn record(&self, commands: &TokenCommands<'_>) {
        // All targets are owned by the runtime until stage completion.
        for &(src, dst) in &self.copies {
            unsafe {
                self.context
                    .record_buffer_copy(commands.command, src, dst, 0, 0, src.size);
            }
        }
    }

    pub(super) fn pending(&self) -> usize {
        self.copies.len()
    }

    pub(super) fn complete(&mut self) {
        self.clear_spare();
        self.spare.extend(self.copies.drain(..).map(|(src, _)| src));
    }

    pub(super) fn recycle(&mut self, buffer: GpuBuffer) {
        if !self.device_copy {
            debug_assert!(!buffer.mapped.is_null());
            self.spare.push(buffer);
        } else {
            unsafe { self.context.destroy_buffer(&buffer) };
        }
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        self.clear_spare();
        if !self.copies.is_empty() {
            // On a failed fence the sources and targets may still be in use.
            // The runtime handles the targets under the same completion guard.
            unsafe {
                let _ = self
                    .context
                    .destroy_completed_buffers(self.copies.iter().map(|(src, _)| src));
            }
        }
    }
}

fn copy_weight(dst: &mut [u8], bytes: &[u8], pool: &ComputePool) {
    if bytes.len() < crate::vulkan::PARALLEL_UPLOAD_MINIMUM
        || pool.n_threads() <= 1
        || pool.is_dispatching_here()
    {
        dst.copy_from_slice(bytes);
        return;
    }
    let base = dst.as_mut_ptr();
    pool.compute(|i, n| {
        let count = bytes.len().div_ceil(n);
        let start = i * count;
        if start < bytes.len() {
            let chunk = &bytes[start..(start + count).min(bytes.len())];
            // The pool joins the disjoint chunks before the mapping is flushed.
            unsafe {
                base.add(start)
                    .copy_from_nonoverlapping(chunk.as_ptr(), chunk.len())
            };
        }
    });
}
