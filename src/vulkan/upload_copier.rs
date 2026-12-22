//! The copies of a weight upload, on their own thread.
//!
//! Uploading a weight is two things: the driver commits the device
//! memory, and the bytes are copied into it. The commit is the slow half
//! — 16 GB/s on the aarch64 box, against 50 GB/s for the copy — and the
//! two do not touch the same thing: the commit is a driver call and the
//! copy is a memcpy into the mapping. So the copy of one weight can run
//! while the next one is being committed.
//!
//! That matters for the Qwen4 device chain, which uploads 35 GB before
//! its first token: the copy is 0.7 s of waiting that the commit hides.
//!
//! **The Vulkan calls stay with the caller.** The Vulkan specification
//! does not let an allocation run against another Vulkan command, so the
//! allocation, the flush and the binding all stay on the thread that owns
//! the device; only the memcpy moves.

use crate::vulkan::{GpuBuffer, VulkanContext};
use std::sync::mpsc::{Receiver, Sender};

/// The bytes of a weight, as a pointer the copy thread may read.
///
/// The model's weights live in the mapping of the GGUF file, which stays
/// mapped for the whole session, and the copy reads them while the
/// upload runs. The pointer travels to the copy thread because a scoped
/// thread cannot borrow the caller's data.
struct WeightBytes {
    address: *const u8,
    len: usize,
}

// SAFETY: the pointer addresses the model's mapped weights, which stay
// mapped for the whole session, and the copy thread only reads them.
unsafe impl Send for WeightBytes {}

impl WeightBytes {
    fn of(bytes: &[u8]) -> Self {
        Self {
            address: bytes.as_ptr(),
            len: bytes.len(),
        }
    }

    /// The bytes, as a slice.
    ///
    /// # Safety
    ///
    /// The caller has to keep the mapping alive for as long as the slice
    /// is used.
    unsafe fn as_slice(&self) -> &[u8] {
        std::slice::from_raw_parts(self.address, self.len)
    }
}

/// One weight waiting to be copied into the device memory.
enum CopyJob {
    /// A Q8_0 matrix in the flat layout: the copy transposes the rows.
    Flat {
        address: usize,
        weight: WeightBytes,
        n_in: usize,
        n_out: usize,
    },
    /// Bytes as they are.
    Bytes { address: usize, bytes: WeightBytes },
}

/// The copies of an upload, on their own thread.
///
/// The caller allocates the memory, hands the buffer to the copier, and
/// waits for the copy when it needs the weight. The copier runs one copy
/// at a time, which is enough: the commit it hides is three times longer
/// than the copy itself.
pub(crate) struct UploadCopier {
    jobs: Option<Sender<CopyJob>>,
    done: Receiver<()>,
}

impl UploadCopier {
    /// Start a copier on the given scope.
    ///
    /// The scope owns the thread, so the copier has to be created inside
    /// it.
    pub(crate) fn spawn<'scope, 'env>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        context: &'static VulkanContext,
    ) -> Self {
        let (jobs, job_receiver) = std::sync::mpsc::channel();
        let (done_sender, done) = std::sync::mpsc::channel();
        scope.spawn(move || {
            for job in job_receiver {
                match job {
                    CopyJob::Flat {
                        address,
                        weight,
                        n_in,
                        n_out,
                    } => unsafe {
                        let bytes = weight.as_slice();
                        context.copy_flat_q8_0_into(address, bytes, n_in, n_out);
                    },
                    CopyJob::Bytes { address, bytes } => unsafe {
                        let bytes = bytes.as_slice();
                        let padded = crate::vulkan::VulkanContext::padded_size(bytes.len());
                        context.copy_bytes_into(address, bytes, padded);
                    },
                }
                // The copy is done; the caller may flush and bind now.
                let _ = done_sender.send(());
            }
        });
        Self {
            jobs: Some(jobs),
            done,
        }
    }

    /// Copy a Q8_0 matrix in the flat layout into an allocated buffer.
    pub(crate) fn queue_flat(
        &mut self,
        buffer: &GpuBuffer,
        weight: &[u8],
        n_in: usize,
        n_out: usize,
    ) {
        let jobs = self.jobs.as_ref().expect("the copier is closed");
        jobs.send(CopyJob::Flat {
            address: buffer.mapped as usize,
            weight: WeightBytes::of(weight),
            n_in,
            n_out,
        })
        .expect("the copier thread is gone");
    }

    /// Copy bytes as they are into an allocated buffer.
    pub(crate) fn queue_bytes(&mut self, buffer: &GpuBuffer, bytes: &[u8]) {
        let jobs = self.jobs.as_ref().expect("the copier is closed");
        jobs.send(CopyJob::Bytes {
            address: buffer.mapped as usize,
            bytes: WeightBytes::of(bytes),
        })
        .expect("the copier thread is gone");
    }

    /// Wait for the next copy to finish.
    ///
    /// The caller flushes the mapping and binds the buffer: those are
    /// Vulkan calls and they belong to the thread that owns the device.
    pub(crate) fn wait(&mut self) {
        self.done.recv().expect("the copier thread is gone");
    }
}
