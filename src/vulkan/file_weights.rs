//! Read-only, page-aligned imports of large GGUF tensors on unified memory.
//! Keep small constants and buffers without an owned mapping on the upload path.

use super::{GpuBuffer, VulkanContext, VulkanError};
use ash::vk;
use memmap2::Mmap;
use std::{ops::Range, sync::Arc};

const HANDLE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
const MIN_WEIGHT: usize = 8 << 20;
const MAX_SPAN: usize = 512 << 20;

pub(crate) type WeightRange = (GpuBuffer, u64, u64);

pub(crate) struct FileWeights {
    context: &'static VulkanContext,
    owner: Option<Arc<Mmap>>,
    spans: Vec<(usize, GpuBuffer)>,
}

fn page_ranges(
    file: Range<usize>,
    tensors: &[&[u8]],
    page: usize,
    offset_alignment: usize,
    min_weight: usize,
    max_span: usize,
) -> Vec<Range<usize>> {
    if !page.is_power_of_two() || !offset_alignment.is_power_of_two() {
        return Vec::new();
    }
    let mut ranges: Vec<_> = tensors
        .iter()
        .filter_map(|tensor| {
            let start = tensor.as_ptr() as usize;
            let aligned = start & !(page - 1);
            // Use only complete pages owned by this mapping. The last tensor,
            // unaligned views and tensors backed by a different file can copy.
            let end = start
                .checked_add(tensor.len())?
                .checked_next_multiple_of(page)?;
            (tensor.len() >= min_weight
                && aligned >= file.start
                && end <= file.end
                && (start - aligned).is_multiple_of(offset_alignment)
                && end - aligned <= max_span)
                .then_some(aligned..end)
        })
        .collect();
    ranges.sort_unstable_by_key(|r| r.start);
    let mut spans: Vec<Range<usize>> = Vec::new();
    for range in ranges {
        if let Some(prev) = spans.last_mut() {
            // Adjacent tensors can share a page. Never import one page twice.
            if range.start <= prev.end && range.end - prev.start <= max_span {
                prev.end = prev.end.max(range.end);
                continue;
            }
            if range.start < prev.end {
                continue;
            }
        }
        spans.push(range);
    }
    spans
}

impl FileWeights {
    /// Import the eligible pages of `mapping` as read-only storage buffers.
    ///
    /// The tensors are views into `mapping`, so the caller keeps its own
    /// reference alive for as long as it reads those slices. This struct
    /// holds a reference of its own, so the **pages** stay valid even after
    /// the caller drops its handle -- but a slice the caller passed in is
    /// only valid while the caller's own reference is. Pass a clone.
    ///
    /// A tensor is imported only when all of this holds:
    ///
    /// - it is at least `MIN_WEIGHT` bytes;
    /// - it lies inside this mapping, and the pages it covers are complete;
    /// - its start is aligned to the host pointer alignment **and** the
    ///   remainder inside that first page is a multiple of the device's
    ///   `min_storage_buffer_offset_alignment`.
    ///
    /// The last two are independent conditions: a tensor that starts inside
    /// a page is imported at the page's start only when the remainder is a
    /// legal descriptor offset. Which tensors qualify therefore depends on
    /// the GGUF's own alignment and on the device's limit -- the ones that
    /// do not qualify are simply not imported.
    pub(crate) fn new(
        context: &'static VulkanContext,
        mapping: Option<Arc<Mmap>>,
        tensors: &[&[u8]],
    ) -> Result<Self, VulkanError> {
        Self::import(context, mapping, |file, page, alignment| {
            page_ranges(file, tensors, page, alignment, MIN_WEIGHT, MAX_SPAN)
        })
    }

    /// Include narrow key/value projections and vocabulary heads larger than
    /// 512 MiB. For a small auxiliary GGUF, import its complete pages once.
    pub(crate) fn streaming(
        context: &'static VulkanContext,
        mapping: Option<Arc<Mmap>>,
        matrices: Option<&[&[u8]]>,
    ) -> Result<Self, VulkanError> {
        Self::import(context, mapping, |file, page, alignment| {
            const LIMIT: usize = 1 << 30;
            if let Some(tensors) = matrices {
                page_ranges(file, tensors, page, alignment, 1 << 20, LIMIT)
            } else if page.is_power_of_two()
                && file.start.is_multiple_of(page)
                && page <= LIMIT
                && (page..=2 * LIMIT).contains(&file.len())
            {
                // The vision file just exceeds one span. A matrix crossing
                // the boundary uses the ordinary upload path.
                let end = file.end / page * page;
                (file.start..end)
                    .step_by(LIMIT)
                    .map(|at| at..at + (end - at).min(LIMIT))
                    .collect()
            } else {
                Vec::new()
            }
        })
    }

    fn import(
        context: &'static VulkanContext,
        mapping: Option<Arc<Mmap>>,
        select: impl FnOnce(Range<usize>, usize, usize) -> Vec<Range<usize>>,
    ) -> Result<Self, VulkanError> {
        let mut result = Self {
            context,
            owner: None,
            spans: Vec::new(),
        };
        let Some(file) = mapping.filter(|_| context.external_memory_host) else {
            return Ok(result);
        };
        // SAFETY: device selection checked the extension and Vulkan 1.1.
        let (page, host) = unsafe {
            let info = vk::PhysicalDeviceExternalBufferInfo::builder()
                .handle_type(HANDLE)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
            let mut props = vk::ExternalBufferProperties::default();
            context
                .instance
                .get_physical_device_external_buffer_properties(
                    context._physical_device,
                    &info,
                    &mut props,
                );
            let flags = props.external_memory_properties.external_memory_features;
            if !flags.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                || flags.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
            {
                return Ok(result);
            }
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut properties = vk::PhysicalDeviceProperties2::builder().push_next(&mut host);
            context
                .instance
                .get_physical_device_properties2(context._physical_device, &mut properties);
            let mut loaded = true;
            let api = vk::ExtExternalMemoryHostFn::load(|name| {
                match context
                    .instance
                    .get_device_proc_addr(context.device.handle(), name.as_ptr())
                {
                    Some(function) => function as *const _,
                    None => {
                        loaded = false;
                        std::ptr::null()
                    }
                }
            });
            if !loaded {
                return Ok(result);
            }
            (host.min_imported_host_pointer_alignment as usize, api)
        };
        let base = file.as_ptr() as usize;
        let alignment = context.limits.min_storage_buffer_offset_alignment as usize;
        let ranges = select(base..base + file.len(), page, alignment);
        result.owner = Some(Arc::clone(&file));
        for range in ranges {
            let pages = &file[range.start - base..range.end - base];
            // SAFETY: only complete pages from the retained immutable mapping
            // are imported. The storage bindings are used as read-only weights.
            if let Some(buffer) = unsafe { import_pages(context, &host, pages)? } {
                result.spans.push((range.start, buffer));
            }
        }
        Ok(result)
    }

    /// The buffer, offset and length of an imported tensor.
    ///
    /// `None` when the tensor was not imported -- too small, outside the
    /// mapping, or not aligned the way a descriptor offset has to be. The
    /// caller then uploads the tensor the ordinary way; the length is
    /// rounded up to a word because a descriptor range has to be a multiple
    /// of four, and the kernels read whole blocks, so the extra bytes are
    /// never read.
    pub(crate) fn range(&self, tensor: &[u8]) -> Option<WeightRange> {
        let start = tensor.as_ptr() as usize;
        let alignment = self
            .context
            .limits
            .min_storage_buffer_offset_alignment
            .max(1);
        let length = tensor.len().checked_next_multiple_of(4)? as u64;
        self.spans.iter().find_map(|&(base, buffer)| {
            let offset = start.checked_sub(base)? as u64;
            (offset.is_multiple_of(alignment) && offset.checked_add(length)? <= buffer.size)
                .then_some((buffer, offset, length))
        })
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.spans.iter().map(|(_, b)| b.size).sum()
    }
}

impl Drop for FileWeights {
    fn drop(&mut self) {
        // On an unrecoverable submission failure, buffers still referenced
        // by the device must retain their backing pages too.
        let buffers = self.spans.iter().map(|(_, b)| b);
        if !self.spans.is_empty()
            && unsafe { self.context.destroy_completed_buffers(buffers) }.is_err()
        {
            std::mem::forget(self.owner.take());
        }
    }
}

// The caller owns an aligned, immutable host allocation for the lifetime of
// the Vulkan memory. Unsupported imports leave the ordinary upload available.
unsafe fn import_pages(
    context: &VulkanContext,
    api: &vk::ExtExternalMemoryHostFn,
    pages: &[u8],
) -> Result<Option<GpuBuffer>, VulkanError> {
    let device = &context.device;
    let pointer = pages.as_ptr().cast_mut().cast();
    let mut types = vk::MemoryHostPointerPropertiesEXT::default();
    let result =
        (api.get_memory_host_pointer_properties_ext)(device.handle(), HANDLE, pointer, &mut types);
    if result == vk::Result::ERROR_INVALID_EXTERNAL_HANDLE {
        return Ok(None);
    }
    let failed = |error| match error {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            VulkanError::OutOfMemory
        }
        _ => VulkanError::InitFailed(format!("mapped weight import: {error:?}")),
    };
    result.result().map_err(failed)?;
    let size = pages.len() as u64;
    let mut external = vk::ExternalMemoryBufferCreateInfo::builder().handle_types(HANDLE);
    let info = vk::BufferCreateInfo::builder()
        .size(size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .push_next(&mut external);
    let buffer = device.create_buffer(&info, None).map_err(failed)?;
    let requirements = device.get_buffer_memory_requirements(buffer);
    let properties = context
        .instance
        .get_physical_device_memory_properties(context._physical_device);
    let compatible = types.memory_type_bits & requirements.memory_type_bits;
    let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let index = (0..properties.memory_type_count).find(|&i| {
        compatible & (1 << i) != 0
            && properties.memory_types[i as usize]
                .property_flags
                .contains(flags)
    });
    let Some(index) = index.filter(|_| requirements.size <= size) else {
        device.destroy_buffer(buffer, None);
        return Ok(None);
    };
    let mut import = vk::ImportMemoryHostPointerInfoEXT::builder()
        .handle_type(HANDLE)
        .host_pointer(pointer);
    let allocation = vk::MemoryAllocateInfo::builder()
        .allocation_size(size)
        .memory_type_index(index)
        .push_next(&mut import);
    let memory = match device.allocate_memory(&allocation, None) {
        Ok(memory) => memory,
        Err(error) => {
            device.destroy_buffer(buffer, None);
            return if error == vk::Result::ERROR_INVALID_EXTERNAL_HANDLE {
                Ok(None)
            } else {
                Err(failed(error))
            };
        }
    };
    if let Err(error) = device.bind_buffer_memory(buffer, memory, 0) {
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
        return Err(failed(error));
    }
    context.count_allocation(size);
    Ok(Some(GpuBuffer {
        buffer,
        memory,
        size,
        allocation_bytes: size,
        mapped: std::ptr::null_mut(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_weight_pages_share_boundaries_and_reject_unowned_or_incomplete_pages() {
        const PAGE: usize = 16384;
        let allocation = vec![0u8; MIN_WEIGHT * 3 + PAGE * 3];
        let p = allocation.as_ptr() as usize;
        let offset = p.next_multiple_of(PAGE) - p;
        let file = &allocation[offset..];
        let start = file.as_ptr() as usize;
        let first = &file[32..32 + MIN_WEIGHT];
        let second = &file[32 + MIN_WEIGHT..32 + MIN_WEIGHT * 2];
        let last = &file[32 + MIN_WEIGHT * 2..32 + MIN_WEIGHT * 3];
        let bounds = start..start + MIN_WEIGHT * 3 + 32;
        assert_eq!(
            page_ranges(
                bounds.clone(),
                &[second, last, first, second],
                PAGE,
                16,
                MIN_WEIGHT,
                MAX_SPAN
            ),
            [start..start + MIN_WEIGHT * 2 + PAGE]
        );
        let other = vec![0u8; MIN_WEIGHT];
        let invalid = [&file[..512], &file[1..1 + MIN_WEIGHT], &other];
        assert!(page_ranges(bounds.clone(), &invalid, PAGE, 16, MIN_WEIGHT, MAX_SPAN).is_empty());
        assert!(page_ranges(bounds.clone(), &[first], PAGE, 256, MIN_WEIGHT, MAX_SPAN).is_empty());
        assert!(page_ranges(bounds, &[first], 0, 16, MIN_WEIGHT, MAX_SPAN).is_empty());
    }

    #[test]
    #[ignore = "requires Apple Vulkan with VK_EXT_external_memory_host"]
    fn streaming_import_skips_the_incomplete_final_page() {
        let context = crate::vulkan::leaked_test_context();
        if !context.external_memory_host {
            return;
        }
        let bytes = memmap2::MmapMut::map_anon((2 << 20) + 64).unwrap();
        let file = Arc::new(bytes.make_read_only().unwrap());
        let small = &file[..1 << 20];
        let end = &file[2 << 20..];
        let matrices = [small, end];
        for tensors in [Some(matrices.as_slice()), None] {
            let imported = FileWeights::streaming(context, Some(file.clone()), tensors).unwrap();
            assert!(imported.range(small).is_some());
            assert!(imported.range(end).is_none());
            assert!(imported.range(&file[1..64]).is_none());
        }
    }

    #[test]
    #[ignore = "requires Apple Vulkan with VK_EXT_external_memory_host"]
    fn file_weight_import_binds_offsets_and_keeps_pages_alive() {
        use crate::vulkan::ops::{
            f32_region, GpuMatmulMode, GpuWeightFormat, Qwen3Ops, TokenCommands,
        };
        let context = crate::vulkan::leaked_test_context();
        if !context.external_memory_host {
            eprintln!("skipping file import on this driver");
            return;
        }
        const WIDTH: usize = 2048;
        const ROWS: usize = 1024;
        const OFFSET: usize = 32;
        let mut map = memmap2::MmapMut::map_anon(MIN_WEIGHT * 2 + 65536).unwrap();
        for (i, row) in map[OFFSET..OFFSET + 2 * MIN_WEIGHT]
            .chunks_exact_mut(WIDTH * 4)
            .enumerate()
        {
            row[..4].copy_from_slice(&((i + 1) as f32).to_le_bytes());
        }
        let file = Arc::new(map.make_read_only().unwrap());
        let weak = Arc::downgrade(&file);
        let a = &file[OFFSET..OFFSET + MIN_WEIGHT];
        let b = &file[OFFSET + MIN_WEIGHT..OFFSET + 2 * MIN_WEIGHT];
        let weights = FileWeights::new(context, Some(file.clone()), &[a, b]).unwrap();
        assert_eq!(weights.spans.len(), 1);
        let (a, b) = (weights.range(a).unwrap(), weights.range(b).unwrap());
        assert_eq!(b.1 - a.1, MIN_WEIGHT as u64);
        drop(file);
        assert!(weak.upgrade().is_some());
        let mut size = 0;
        let input = f32_region(&mut size, WIDTH).unwrap();
        let output = f32_region(&mut size, ROWS).unwrap();
        let mut ops = Qwen3Ops::new_with_size(context, size, 4).unwrap();
        ops.write_f32(input, &[1.0; WIDTH]).unwrap();
        for (j, view) in [a, b].into_iter().enumerate() {
            let binding = ops
                .bind_weight_ranges_mode(&[view], &[GpuWeightFormat::F32], GpuMatmulMode::Dot)
                .unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            ops.record_weight_matmul_rows(
                &commands,
                binding,
                input,
                input,
                input,
                input,
                input,
                input,
                &[(output, ROWS, ROWS * 4)],
                WIDTH,
                1,
                WIDTH,
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            for (i, &value) in ops.read_f32(output, ROWS).unwrap().iter().enumerate() {
                assert!(
                    (value - (1 + j * ROWS + i) as f32).abs() < 1e-5,
                    "view {j}, row {i}: {value}"
                );
            }
        }
        drop(ops);
        drop(weights);
        assert!(weak.upgrade().is_none());
    }
}
