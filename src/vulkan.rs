//! Vulkan compute backend for Q8_0 matmul.
//!
//! v2 architecture (2026-08): weights are uploaded **once** into persistently
//! mapped device buffers and cached by `(data_ptr, len)` — mmap weight slices
//! are stable for the process lifetime, so every matmul after the first is a
//! cache hit. Input/scale/output buffers are persistent and grown on demand.
//! One dispatch covers **all** output rows (callers must route the full-range
//! matmul here from a single thread — see `parallel::matmul_q8_0_quantized_
//! parallel_rows`, where thread 0 submits and the rest return immediately).
//!
//! Memory: buffers use HOST_VISIBLE | HOST_COHERENT (preferring DEVICE_LOCAL
//! when the heap offers it). On UMA iGPUs (Intel Xe) this is zero-copy system
//! memory; discrete GPUs later want a staging → DEVICE_LOCAL upload path.

#[cfg(feature = "vulkan")]
pub(crate) mod cooperative;
#[cfg(feature = "vulkan")]
pub(crate) mod dense;
#[cfg(feature = "vulkan")]
pub(crate) mod dory;
#[cfg(feature = "vulkan")]
pub(crate) mod file_weights;
pub(crate) mod flung;
#[cfg(feature = "vulkan")]
pub(crate) mod hy;
pub(crate) mod matmul_iq;
pub(crate) mod matmul_iq4_xs;
#[cfg(feature = "vulkan")]
pub(crate) mod matmul_q4k;
#[cfg(all(test, feature = "vulkan"))]
pub(crate) mod wan_bench;
// The K-quant shader arithmetic, simulated on the CPU, for the tests only:
// nothing outside the tests calls it, so a non-test build would only warn
// about it. It needs no device and no GPU feature beyond the module it lives
// in, and it is not architecture-specific: the shader transcribes the shared
// K-quant order (`src/ops/quant/kquant_i32_first.rs`), so the check runs
// wherever the tests run.
#[cfg(all(test, feature = "vulkan"))]
pub(crate) mod kquant_parity;
#[cfg(feature = "vulkan")]
mod memory_budget;
#[cfg(feature = "vulkan")]
pub(crate) mod nemotron_h;
#[cfg(feature = "vulkan")]
pub(crate) mod ops;
#[cfg(feature = "vulkan")]
pub(crate) mod q8_layout;
#[cfg(feature = "vulkan")]
pub(crate) mod qwen3;
#[cfg(feature = "vulkan")]
pub(crate) mod qwen35;
#[cfg(feature = "vulkan")]
pub(crate) mod qwen4;
#[cfg(feature = "vulkan")]
pub(crate) mod qwen4_chain;
#[cfg(feature = "vulkan")]
pub(crate) mod qwen_drive;
#[cfg(feature = "vulkan")]
pub(crate) mod timestral;
#[cfg(feature = "vulkan")]
pub(crate) mod upload_copier;
#[cfg(feature = "vulkan")]
pub(crate) mod weight_transpose;
#[cfg(feature = "vulkan")]
pub(crate) mod yue2;
#[cfg(feature = "vulkan")]
mod zimage_probe;
#[cfg(feature = "vulkan")]
#[doc(hidden)]
pub use ops::{
    dump_dispatch_trace, run_batched_matmul_check, run_qwen3_operator_check, silu_ffn_scale_probe,
};

#[cfg(feature = "vulkan")]
use ash::vk;
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "vulkan")]
const SHADER: &[u8] = include_bytes!("../shaders/bin/q8_matmul.spv");
#[cfg(feature = "vulkan")]
const SHADER_DP4A: &[u8] = include_bytes!("../shaders/bin/q8_matmul_dp4a.spv");
#[cfg(feature = "vulkan")]
const Q8_SHARED_BYTES: u32 = (4096 + 64) * 4;

/// Set when a GPU matmul fails at runtime: all subsequent calls fall back to
/// CPU without retrying the broken path.
#[cfg(feature = "vulkan")]
static GPU_BROKEN: AtomicBool = AtomicBool::new(false);

/// Cumulative submission-phase timings in microseconds, dumped on demand by
/// `dump_submit_trace`. Only accumulated when `RUST_GPU_SUBMIT_TRACE` is set so
/// the hot path stays branch-free for normal runs.
#[cfg(feature = "vulkan")]
struct SubmitTrace {
    count: AtomicU64,
    record: AtomicU64,
    submit: AtomicU64,
    wait: AtomicU64,
    wait_idle: AtomicU64,
    reset: AtomicU64,
}

#[cfg(feature = "vulkan")]
static SUBMIT_TRACE: SubmitTrace = SubmitTrace {
    count: AtomicU64::new(0),
    record: AtomicU64::new(0),
    submit: AtomicU64::new(0),
    wait: AtomicU64::new(0),
    wait_idle: AtomicU64::new(0),
    reset: AtomicU64::new(0),
};

#[cfg(feature = "vulkan")]
static SUBMIT_TRACE_ENABLED: AtomicBool = AtomicBool::new(false);

/// Report where submission wall-clock goes: `end/reset_fences/queue_submit`,
/// `wait_for_fences` (the GPU actually executing), `end+record` around it, and
/// `reset/begin_command_buffer`. Printed to stderr from `get_vulkan_context`.
#[cfg(feature = "vulkan")]
pub fn dump_submit_trace() {
    if !SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let count = SUBMIT_TRACE.count.load(Ordering::Relaxed);
    let micros = |name: &str, value: u64| {
        let ms = value as f64 / 1000.0;
        let per = if count > 0 { ms / count as f64 } else { 0.0 };
        eprintln!("[GPU-TRACE] {name}: {ms:.1}ms total, {per:.3}ms/submission");
    };
    eprintln!("[GPU-TRACE] submissions={count}");
    micros(
        "record   (end+reset_fences+submit+wait)",
        SUBMIT_TRACE.record.load(Ordering::Relaxed),
    );
    micros(
        "  queue_submit",
        SUBMIT_TRACE.submit.load(Ordering::Relaxed),
    );
    micros(
        "  wait_for_fences (GPU executes)",
        SUBMIT_TRACE.wait.load(Ordering::Relaxed),
    );
    micros(
        "  wait_idle (the device runs the previous submission)",
        SUBMIT_TRACE.wait_idle.load(Ordering::Relaxed),
    );
    micros(
        "reset+begin_command_buffer",
        SUBMIT_TRACE.reset.load(Ordering::Relaxed),
    );
}

#[cfg(feature = "vulkan")]
pub fn gpu_broken() -> bool {
    GPU_BROKEN.load(Ordering::Relaxed)
}

#[cfg(feature = "vulkan")]
pub fn mark_gpu_broken(reason: &str) {
    if !GPU_BROKEN.swap(true, Ordering::Relaxed) {
        eprintln!("[GPU] Vulkan disabled after error: {reason}. Falling back to CPU.");
    }
}

/// Clear the process-wide breaker so a test that deliberately failed the
/// device does not force every later test onto the CPU.
#[cfg(all(test, feature = "vulkan"))]
pub fn reset_gpu_broken_for_test() {
    GPU_BROKEN.store(false, Ordering::Relaxed);
}

/// The validation layer reports through this callback; without it the layer
/// keeps quiet and the hazards we are hunting stay invisible.
#[cfg(feature = "vulkan")]
unsafe extern "system" fn validation_log(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if data.is_null() {
        return vk::FALSE;
    }
    let callback = &*data;
    let message = if callback.p_message.is_null() {
        String::new()
    } else {
        std::ffi::CStr::from_ptr(callback.p_message)
            .to_string_lossy()
            .into_owned()
    };
    let id = if callback.p_message_id_name.is_null() {
        String::new()
    } else {
        std::ffi::CStr::from_ptr(callback.p_message_id_name)
            .to_string_lossy()
            .into_owned()
    };
    eprintln!("[GPU-VALIDATION] severity={severity:?} type={types:?} id={id}: {message}");
    vk::FALSE
}

#[cfg(feature = "vulkan")]
pub struct VulkanContext {
    entry: std::mem::ManuallyDrop<ash::Entry>,
    instance: ash::Instance,
    device: ash::Device,
    _physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    /// The queue the keep-alive runs on.
    keepalive_queue: vk::Queue,
    queue_family: u32,
    /// The queue families of the device and how many queues each has.
    ///
    /// One queue is one stream of work: a keep-alive on it can only
    /// queue behind the real work, never run beside it. A second queue
    /// would let the device stay busy while the host waits.
    queue_families: Vec<(u32, u32)>,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    /// A second command buffer, fence and lock.
    ///
    /// The first command buffer belongs to every other path, and its lock
    /// is held from the beginning of a recording to the end of the wait:
    /// the buffer must not be recorded again while the device is still
    /// running it. A second buffer with a second lock lets the Qwen4
    /// chain record the next layer into it while the device runs the
    /// current one, which is what hides the host's recording time.
    secondary_command_buffer: vk::CommandBuffer,
    secondary_fence: vk::Fence,
    secondary_mutex: Mutex<CommandSubmission>,
    /// Weights keyed by (data_ptr, byte_len); mmap slices are stable, so the
    /// first matmul over a tensor uploads it and every later call is a hit.
    weight_cache: Mutex<HashMap<(usize, usize), GpuBuffer>>,
    /// Operator pipelines, compiled once per device and shared by every
    /// arena. Building a fresh set per arena compiled every shader again for
    /// each projection, which cost far more than the dispatch itself.
    operator_pipelines: Mutex<Option<Vec<vk::Pipeline>>>,
    /// Whether the device built the tiled weight-only Q4_K kernel.
    ///
    /// The kernel is one of the operator pipelines, so it is compiled once
    /// per device. A driver that cannot build it runs the ordinary
    /// weight-only projection instead, and this flag keeps that fact out
    /// of the arenas.
    tiled_q4_k_compiled: AtomicBool,
    /// The per-device Q8_0 fast path can fail independently of Q4_K.
    tiled_q8_0_compiled: AtomicBool,
    /// Whether the device built the wide-chunk F32 projection.
    ///
    /// That kernel needs a 256-invocation workgroup, which a device may not
    /// offer. A device that cannot has to run the small F32 kernel instead,
    /// and this flag keeps that fact out of the arenas.
    f32_small_wide_compiled: AtomicBool,
    /// Whether the device can run cooperative matrix instructions.
    ///
    /// That is what the device reports; whether the feature is enabled on
    /// it is another matter, because the spike's device enables it and the
    /// models' device does not.
    cooperative_matrix: bool,
    /// Whether the cooperative matrix feature is enabled on this device.
    ///
    /// Only a diagnostic device enables it: the memory model that comes
    /// with it changes how the driver compiles every shader, so the models'
    /// device leaves both alone and the spike's slot holds a placeholder.
    cooperative_matrix_enabled: bool,
    /// Whether the Vulkan memory model is enabled on this device.
    ///
    /// The memory model changes how the driver compiles every shader on the
    /// device, so only the diagnostic device turns it on. The models' device
    /// leaves it alone, which is what keeps the spike from reaching the
    /// production path.
    vulkan_memory_model_enabled: bool,
    /// Whether the device can run shaders in the Vulkan memory model.
    ///
    /// That is what the device reports; whether the model is enabled on it
    /// is another matter, for the same reason the cooperative matrix
    /// feature has two answers.
    vulkan_memory_model: bool,
    /// Whether the device built the cooperative matrix spike.
    ///
    /// The spike is a diagnostic, not a production kernel: a device that
    /// cannot build it runs everything else as usual, and the spike's test
    /// declines instead of failing.
    coop_gemm_compiled: AtomicBool,
    /// Whether the device built the narrow convolution tile.
    ///
    /// The narrow tile serves only the convolutions whose output has few
    /// channels, and it is optional: a device whose driver cannot build it
    /// runs the wide tile instead, which computes the same numbers and
    /// throws away the channels it does not need.
    conv3d_tiled_small_compiled: AtomicBool,
    /// The timestamp query pool, when the device has timestamp queries.
    ///
    /// A mark in a submission writes a timestamp into this pool, and the
    /// marks are read back after the submission. That is what turns "the
    /// layer takes this long" into "this phase of the layer takes this
    /// long": without it the only numbers available are the isolated
    /// ones, which are measured on an idle device and inflated by the
    /// submission each of them pays.
    timestamp_pool: Option<vk::QueryPool>,
    /// Nanoseconds one timestamp tick is worth.
    timestamp_period: f32,
    /// How many timestamps one submission may write.
    timestamp_capacity: u32,
    /// The keep-alive, built on the first use.
    ///
    /// The device drops to a low clock when it has nothing to do, and the
    /// wake-up costs more than the work itself, so the host gives it
    /// something to do while the host computes the rest of a layer.
    keepalive: Mutex<Option<Keepalive>>,
    /// Persistent I/O buffers, grown on demand.
    io_state: Mutex<IoState>,
    mutex: Mutex<CommandSubmission>,
    #[cfg(test)]
    fail_fence_wait: AtomicBool,
    #[cfg(test)]
    fail_wait_idle: AtomicBool,
    #[cfg(test)]
    command_resets: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    idle_waits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    device_name: String,
    /// The device can import memory from a file descriptor.
    external_memory_fd: bool,
    external_memory_host: bool,
    shader_float16: bool,
    shader_float64: bool,
    /// Device reports `VK_KHR_shader_integer_dot_product`, so the packed 4x int8
    /// matmul variant can use `dotPacked4x8EXT` instead of four scalar multiplies.
    integer_dot_product: bool,
    limits: vk::PhysicalDeviceLimits,
    /// True when the chosen physical device is a software ICD
    /// (`VK_PHYSICAL_DEVICE_TYPE_CPU` — Mesa `llvmpipe`, Google's
    /// `swiftshader`, etc.). Software ICDs run the compute shaders on
    /// the host CPU, which is almost always slower than the hand-tuned
    /// AVX2/FMA kernels we already have; `gpu_matmul_active()` checks
    /// this and refuses to dispatch, so `--gpu` becomes a no-op on
    /// such devices and the engine stays on the CPU path.
    is_software_icd: bool,
    submission_count: std::sync::atomic::AtomicU64,
    counters: ComputeCounters,
    /// Completed-matmul generation. Thread 0 bumps it after the fence wait;
    /// other pool threads block on it before touching the matmul output
    /// (their post-matmul work — silu, residual — must see the GPU result).
    completed_gen: std::sync::atomic::AtomicU64,
    /// Cached Qwen3 operator contracts. The common attention boundary is
    /// independent of weight storage; activation quantizers are checked only
    /// when a model actually dispatches through that path.
    qwen3_core_contract: OnceLock<Result<(), String>>,
    q8_0_activation_contract: OnceLock<Result<(), String>>,
    q8_k_activation_contract: OnceLock<Result<(), String>>,
    /// The validation messenger, alive as long as the instance is.
    debug_messenger: Option<(ash::extensions::ext::DebugUtils, vk::DebugUtilsMessengerEXT)>,
}

/// Persistent activation staging buffers. Capacities grow to the largest
/// matmul seen; sizes shrink rarely in practice (vocab dominates).
#[cfg(feature = "vulkan")]
struct IoState {
    input_q8: Option<GpuBuffer>,
    scales: Option<GpuBuffer>,
    output: Option<GpuBuffer>,
}

/// Protected by VulkanContext::mutex along with the shared command buffer/fence.
#[cfg(feature = "vulkan")]
#[derive(Default)]
struct CommandSubmission {
    shutdown: bool,
    uncertain: bool,
    retired_weights: Vec<GpuBuffer>,
}

#[cfg(feature = "vulkan")]
impl CommandSubmission {
    fn submit(
        &mut self,
        submit: impl FnOnce() -> Result<(), VulkanError>,
    ) -> Result<(), VulkanError> {
        self.uncertain = true;
        submit()?;
        self.uncertain = false;
        Ok(())
    }

    fn confirm_idle(
        &mut self,
        wait: impl FnOnce() -> Result<(), VulkanError>,
    ) -> Result<(), VulkanError> {
        if self.uncertain {
            wait()?;
            self.uncertain = false;
        }
        Ok(())
    }
}

#[cfg(feature = "vulkan")]
impl Default for IoState {
    fn default() -> Self {
        Self {
            input_q8: None,
            scales: None,
            output: None,
        }
    }
}

/// Device-wide counters. Host bytes include mapped UMA copies; allocation peaks
/// count Vulkan buffers, not process RSS or total driver memory.
#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Debug, Default)]
pub struct ComputeStats {
    pub submissions: u64,
    pub static_uploads: u64,
    pub static_upload_bytes: u64,
    /// Uploads that wanted device memory and got host memory instead.
    pub device_upload_fallbacks: u64,
    pub host_write_bytes: u64,
    pub host_read_bytes: u64,
    pub transfer_submissions: u64,
    pub live_allocation_bytes: u64,
    pub peak_allocation_bytes: u64,
}
#[cfg(feature = "vulkan")]
impl ComputeStats {
    pub fn since(self, before: Self) -> Self {
        Self {
            submissions: self.submissions.saturating_sub(before.submissions),
            static_uploads: self.static_uploads.saturating_sub(before.static_uploads),
            static_upload_bytes: self
                .static_upload_bytes
                .saturating_sub(before.static_upload_bytes),
            device_upload_fallbacks: self
                .device_upload_fallbacks
                .saturating_sub(before.device_upload_fallbacks),
            host_write_bytes: self
                .host_write_bytes
                .saturating_sub(before.host_write_bytes),
            host_read_bytes: self.host_read_bytes.saturating_sub(before.host_read_bytes),
            transfer_submissions: self
                .transfer_submissions
                .saturating_sub(before.transfer_submissions),
            live_allocation_bytes: self.live_allocation_bytes,
            peak_allocation_bytes: self.peak_allocation_bytes,
        }
    }
}
#[cfg(feature = "vulkan")]
#[derive(Default)]
struct ComputeCounters {
    static_uploads: AtomicU64,
    static_upload_bytes: AtomicU64,
    /// Uploads that wanted device memory and got host memory instead,
    /// because the device heap was full.
    ///
    /// A host-visible buffer is system memory on a discrete GPU, so the
    /// kernel reads such a weight over PCIe. That is a correct fallback and
    /// a slow one, and nothing else in the process says which happened.
    device_upload_fallbacks: AtomicU64,
    host_write_bytes: AtomicU64,
    host_read_bytes: AtomicU64,
    transfer_submissions: AtomicU64,
    live_allocation_bytes: AtomicU64,
    peak_allocation_bytes: AtomicU64,
}

/// The keep-alive: the work the device does while the host is busy.
///
/// The device drops to a low clock when it has nothing to do, and the
/// wake-up costs more than the work itself: a layer's projections take
/// 60 microseconds at full clock and 450 after the device has been idle
/// for a millisecond, and the model has 41 layers, so the idle periods
/// cost the model more than the projections do.
///
/// The keep-alive runs on a command buffer of its own. The main one is
/// reset before every submission, and a keep-alive recorded into it
/// would be pulled out from under the device.
#[cfg(feature = "vulkan")]
struct Keepalive {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    descriptor_set: vk::DescriptorSet,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    /// The command buffer is recorded once and submitted again and again.
    ///
    /// Recording it per layer cost more than the keep-alive was worth:
    /// the reset and the recording are tens of microseconds of host time
    /// per layer, and the model has 41 layers.
    recorded: bool,
    /// The length the command buffer was recorded with.
    ///
    /// A different length needs a different recording: the length is a
    /// push constant, and a command buffer cannot be edited.
    recorded_rounds: u32,
    /// Whether a keep-alive has been submitted yet.
    ///
    /// A fence that has never been submitted is not signalled, and
    /// waiting for one would block until the timeout.
    submitted: bool,
}

/// The keep-alive's scratch buffer, in words.
///
/// The kernel writes one word per thread per round, so the buffer only
/// has to hold the threads.
///
/// The count is the point: a keep-alive of a few dozen threads leaves
/// the device idle as far as its clock is concerned -- the boost only
/// follows the occupancy -- so it has to fill the device. One group of
/// 64 threads is not even a thousandth of it.
#[cfg(feature = "vulkan")]
const KEEPALIVE_WORDS: u32 = 32 * 1024;

/// The keep-alive's groups: one per 64 threads.
#[cfg(feature = "vulkan")]
const KEEPALIVE_GROUPS: u32 = KEEPALIVE_WORDS / 64;

/// The keep-alive's shader.
#[cfg(feature = "vulkan")]
const KEEPALIVE_SHADER: &[u8] = include_bytes!("../shaders/bin/keepalive.spv");

#[cfg(feature = "vulkan")]
pub(crate) struct GpuBuffer {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) size: u64,
    allocation_bytes: u64,
    pub(crate) mapped: *mut u8,
}

#[cfg(feature = "vulkan")]
impl GpuBuffer {
    fn mapped_range(
        &self,
        offset: u64,
        size: u64,
        atom_size: u64,
    ) -> Result<vk::MappedMemoryRange, VulkanError> {
        let end = offset
            .checked_add(size)
            .filter(|&end| end <= self.size)
            .ok_or_else(|| VulkanError::UnsupportedShape("mapped range exceeds buffer".into()))?;
        if size == 0 || !atom_size.is_power_of_two() || self.size > self.allocation_bytes {
            return Err(VulkanError::UnsupportedShape("invalid mapped range".into()));
        }
        // Vulkan requires atom alignment even for HOST_COHERENT memory.
        let start = offset / atom_size * atom_size;
        let end = end
            .div_ceil(atom_size)
            .saturating_mul(atom_size)
            .min(self.allocation_bytes);
        Ok(vk::MappedMemoryRange::builder()
            .memory(self.memory)
            .offset(start)
            .size(end - start)
            .build())
    }
}

#[cfg(feature = "vulkan")]
#[derive(Clone)]
struct DeviceCandidate {
    /// The queue families of the device and how many queues each has.
    queue_counts: Vec<(u32, u32)>,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    name: String,
    device_type: vk::PhysicalDeviceType,
    api_version: u32,
    limits: vk::PhysicalDeviceLimits,
    portability_subset: bool,
    integer_dot_product: bool,
    shader_float16: bool,
    /// The device can run cooperative matrix instructions.
    cooperative_matrix: bool,
    /// Whether the device is a diagnostic one.
    ///
    /// The cooperative matrix spike needs the extension's feature and the
    /// Vulkan memory model, and the memory model changes how the driver
    /// compiles every shader on the device. So they are enabled only on a
    /// device that exists for the spike, never on the one the models run
    /// on.
    diagnostics: bool,
    /// The device can run shaders in the Vulkan memory model, and the device
    /// scope of it.
    vulkan_memory_model: bool,
    vulkan_memory_model_device_scope: bool,
    shader_float64: bool,
    /// The device can import memory from a file descriptor.
    external_memory_fd: bool,
    external_memory_host: bool,
}

#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PipelineVariant {
    Baseline,
    IntegerDotProduct,
}

#[cfg(feature = "vulkan")]
impl DeviceCandidate {
    fn feature_summary(&self) -> String {
        let status = |enabled| if enabled { "supported" } else { "unavailable" };
        format!(
            "int8 dot product: {dot}, shader f16: {f16}, shader f64: {f64}",
            dot = status(self.integer_dot_product),
            f16 = status(self.shader_float16),
            f64 = status(self.shader_float64),
        )
    }

    fn pipeline_variant(&self) -> PipelineVariant {
        if self.integer_dot_product {
            PipelineVariant::IntegerDotProduct
        } else {
            PipelineVariant::Baseline
        }
    }
}

#[cfg(feature = "vulkan")]
struct DeviceResources {
    device: ash::Device,
    queue: vk::Queue,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    /// A second queue of the same family, for the keep-alive.
    ///
    /// One queue is one stream of work: a keep-alive on it queues behind
    /// the real work instead of running beside it. A second queue lets
    /// the device stay busy while the host waits, without the keep-alive
    /// holding up the work that follows it.
    keepalive_queue: vk::Queue,
}

#[cfg(feature = "vulkan")]
impl VulkanContext {
    pub fn new() -> Result<Self, VulkanError> {
        Self::new_with_diagnostics(false)
    }

    /// A device for the diagnostics.
    ///
    /// The cooperative matrix spike needs the extension's feature and the
    /// Vulkan memory model. The memory model changes how the driver
    /// compiles every shader, so the device the models run on leaves it
    /// alone; a diagnostic device turns it on, because the spike is the
    /// only thing that runs there.
    pub fn new_with_diagnostics(diagnostics: bool) -> Result<Self, VulkanError> {
        SUBMIT_TRACE_ENABLED.store(
            std::env::var("RUST_GPU_SUBMIT_TRACE").is_ok(),
            Ordering::Relaxed,
        );
        unsafe {
            let entry = load_entry()?;
            let (instance, instance_api_version, properties2_extension, debug_messenger) =
                Self::create_instance(&entry)?;
            let candidates = match Self::device_candidates(
                &entry,
                &instance,
                instance_api_version,
                properties2_extension,
                diagnostics,
            ) {
                Ok(candidates) => candidates,
                Err(error) => {
                    if let Some((utils, messenger)) = &debug_messenger {
                        utils.destroy_debug_utils_messenger(*messenger, None);
                    }
                    instance.destroy_instance(None);
                    return Err(error);
                }
            };

            let mut failures = Vec::new();
            for candidate in &candidates {
                if let Some(reason) = rejection_reason(candidate) {
                    failures.push(format!("{}: {reason}", candidate.name));
                }
            }

            for candidate in select_device(rank_supported(candidates)) {
                match Self::create_candidate_resources(&instance, &candidate) {
                    Ok(resources) => {
                        eprintln!(
                            "[GPU] Vulkan device: {} ({})",
                            candidate.name,
                            candidate.feature_summary(),
                        );
                        // The timestamp pool: one for the whole session,
                        // because a query pool cannot be resized and the
                        // marks of a submission are written into it.
                        let timestamp_capacity = 512u32;
                        // Two command buffers, two halves of the pool: the
                        // marks of a submission must not be reset by the
                        // other buffer's recording.
                        let timestamp_pool = if candidate.limits.timestamp_period > 0.0 {
                            let info = vk::QueryPoolCreateInfo::default();
                            let mut info = info;
                            info.query_type = vk::QueryType::TIMESTAMP;
                            info.query_count = timestamp_capacity * 2;
                            info.flags = vk::QueryPoolCreateFlags::empty();
                            resources.device.create_query_pool(&info, None).ok()
                        } else {
                            None
                        };
                        // The second command buffer and fence, for the
                        // chain that records the next layer while the
                        // device runs the current one.
                        let (secondary_command_buffer, secondary_fence) = unsafe {
                            let buffers = resources
                                .device
                                .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                                    s_type: vk::StructureType::COMMAND_BUFFER_ALLOCATE_INFO,
                                    p_next: std::ptr::null(),
                                    command_pool: resources.command_pool,
                                    level: vk::CommandBufferLevel::PRIMARY,
                                    command_buffer_count: 1,
                                })
                                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                            let fence = resources
                                .device
                                .create_fence(&vk::FenceCreateInfo::default(), None)
                                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                            (buffers[0], fence)
                        };
                        return Ok(Self {
                            entry: std::mem::ManuallyDrop::new(entry),
                            instance,
                            device: resources.device,
                            _physical_device: candidate.physical_device,
                            queue: resources.queue,
                            keepalive_queue: resources.keepalive_queue,
                            queue_family: candidate.queue_family,
                            queue_families: candidate.queue_counts.clone(),
                            pipeline: resources.pipeline,
                            pipeline_layout: resources.pipeline_layout,
                            descriptor_set_layout: resources.descriptor_set_layout,
                            descriptor_pool: resources.descriptor_pool,
                            descriptor_set: resources.descriptor_set,
                            command_pool: resources.command_pool,
                            command_buffer: resources.command_buffer,
                            fence: resources.fence,
                            secondary_command_buffer,
                            secondary_fence,
                            secondary_mutex: Mutex::new(CommandSubmission::default()),
                            weight_cache: Mutex::new(HashMap::new()),
                            operator_pipelines: Mutex::new(None),
                            tiled_q4_k_compiled: AtomicBool::new(false),
                            tiled_q8_0_compiled: AtomicBool::new(false),
                            f32_small_wide_compiled: AtomicBool::new(false),
                            cooperative_matrix: candidate.cooperative_matrix,
                            cooperative_matrix_enabled: candidate.cooperative_matrix
                                && candidate.diagnostics,
                            vulkan_memory_model_enabled: candidate.vulkan_memory_model
                                && candidate.diagnostics,
                            vulkan_memory_model: candidate.vulkan_memory_model,
                            coop_gemm_compiled: AtomicBool::new(false),
                            conv3d_tiled_small_compiled: AtomicBool::new(false),
                            timestamp_pool,
                            timestamp_period: candidate.limits.timestamp_period,
                            timestamp_capacity,
                            keepalive: Mutex::new(None),
                            io_state: Mutex::new(IoState::default()),
                            mutex: Mutex::new(CommandSubmission::default()),
                            #[cfg(test)]
                            fail_fence_wait: AtomicBool::new(false),
                            #[cfg(test)]
                            fail_wait_idle: AtomicBool::new(false),
                            #[cfg(test)]
                            command_resets: std::sync::atomic::AtomicUsize::new(0),
                            #[cfg(test)]
                            idle_waits: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                            device_name: candidate.name,
                            external_memory_fd: candidate.external_memory_fd,
                            external_memory_host: candidate.external_memory_host,
                            shader_float16: candidate.shader_float16,
                            shader_float64: candidate.shader_float64,
                            integer_dot_product: candidate.integer_dot_product,
                            limits: candidate.limits,
                            is_software_icd: candidate.device_type == vk::PhysicalDeviceType::CPU,
                            submission_count: std::sync::atomic::AtomicU64::new(0),
                            counters: ComputeCounters::default(),
                            completed_gen: std::sync::atomic::AtomicU64::new(0),
                            qwen3_core_contract: OnceLock::new(),
                            q8_0_activation_contract: OnceLock::new(),
                            q8_k_activation_contract: OnceLock::new(),
                            debug_messenger,
                        });
                    }
                    Err(error) => failures.push(format!("{}: {error}", candidate.name)),
                }
            }

            if let Some((utils, messenger)) = &debug_messenger {
                utils.destroy_debug_utils_messenger(*messenger, None);
            }
            instance.destroy_instance(None);
            if failures.is_empty() {
                Err(VulkanError::NoComputeDevice)
            } else {
                Err(VulkanError::InitFailed(failures.join("; ")))
            }
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// True when the loader picked a software ICD (Mesa `llvmpipe`,
    /// Google's `swiftshader`, …). Such devices run the compute shaders
    /// on the host CPU; on a 4-core machine the hand-tuned AVX2/FMA
    /// kernels already saturate every core, so a software-Vulkan path
    /// only adds dispatch overhead. `gpu_matmul_active()` short-circuits
    /// when this is true, leaving the engine on the CPU path even
    /// though the user passed `--gpu`.
    pub fn is_software_icd(&self) -> bool {
        self.is_software_icd
    }

    pub(crate) fn supports_shader_float16(&self) -> bool {
        self.shader_float16
    }

    /// Whether the device can run the aligned (F64) kernels.
    ///
    /// The aligned tier transcribes the CPU's F64 reductions, so it needs
    /// `shaderFloat64`. Devices without it run the fast (F32) tier instead.
    pub(crate) fn supports_shader_float64(&self) -> bool {
        self.shader_float64
    }

    /// Whether the device can run cooperative matrix instructions.
    pub(crate) fn supports_cooperative_matrix(&self) -> bool {
        self.cooperative_matrix
    }

    /// Whether the cooperative matrix feature is enabled on this device.
    pub(crate) fn cooperative_matrix_enabled(&self) -> bool {
        self.cooperative_matrix_enabled
    }

    /// Whether the Vulkan memory model is enabled on this device.
    pub(crate) fn vulkan_memory_model_enabled(&self) -> bool {
        self.vulkan_memory_model_enabled
    }

    /// Whether the device can run shaders in the Vulkan memory model.
    pub(crate) fn supports_vulkan_memory_model(&self) -> bool {
        self.vulkan_memory_model
    }

    /// Whether the device built the cooperative matrix spike.
    pub(crate) fn coop_gemm_compiled(&self) -> bool {
        self.coop_gemm_compiled.load(Ordering::Relaxed)
    }

    /// Record whether the device built the cooperative matrix spike.
    pub(crate) fn set_coop_gemm_compiled(&self, compiled: bool) {
        self.coop_gemm_compiled.store(compiled, Ordering::Relaxed);
    }

    /// Whether the device built the narrow convolution tile.
    pub(crate) fn conv3d_tiled_small_compiled(&self) -> bool {
        self.conv3d_tiled_small_compiled.load(Ordering::Relaxed)
    }

    /// Record whether the device built the narrow convolution tile.
    pub(crate) fn set_conv3d_tiled_small_compiled(&self, compiled: bool) {
        self.conv3d_tiled_small_compiled
            .store(compiled, Ordering::Relaxed);
    }

    pub(crate) fn validate_qwen3_core_contract(&self) -> Result<(), String> {
        self.qwen3_core_contract
            .get_or_init(|| ops::check_qwen3_core_contract(self, &mut std::io::stderr()))
            .clone()
    }

    pub(crate) fn validate_q8_0_activation_contract(&self) -> Result<(), String> {
        self.q8_0_activation_contract
            .get_or_init(|| ops::check_q8_0_activation_contract(self))
            .clone()
            .map_err(|error| format!("Q8_0 activation path: {error}"))
    }

    pub(crate) fn validate_q8_k_activation_contract(&self) -> Result<(), String> {
        self.q8_k_activation_contract
            .get_or_init(|| ops::check_q8_k_activation_contract(self))
            .clone()
            .map_err(|error| format!("Q8_K activation path: {error}"))
    }

    /// The largest storage buffer the device accepts, in bytes.
    ///
    /// A model that keeps its arena in one buffer cannot ask for more than
    /// this, whatever the card has free.
    pub fn max_storage_buffer_range(&self) -> usize {
        self.limits.max_storage_buffer_range as usize
    }

    /// The size of the largest memory heap, in bytes.
    ///
    /// A model that plans its resident buffers needs to know how much the
    /// card has; the heaps are what the allocations come out of.
    pub fn device_heap_bytes(&self) -> u64 {
        let properties = unsafe {
            self.instance
                .get_physical_device_memory_properties(self._physical_device)
        };
        properties
            .memory_heaps
            .iter()
            .map(|heap| heap.size)
            .max()
            .unwrap_or(0)
    }

    /// Human-readable memory heaps for diagnosing allocation performance.
    pub fn memory_type_report(&self) -> String {
        let properties = unsafe {
            self.instance
                .get_physical_device_memory_properties(self._physical_device)
        };
        let mut lines = Vec::new();
        for (index, ty) in properties.memory_types.iter().enumerate() {
            let heap = properties.memory_heaps[ty.heap_index as usize];
            let mut flags = Vec::new();
            for (set, name) in [
                (vk::MemoryPropertyFlags::DEVICE_LOCAL, "DEVICE_LOCAL"),
                (vk::MemoryPropertyFlags::HOST_VISIBLE, "HOST_VISIBLE"),
                (vk::MemoryPropertyFlags::HOST_CACHED, "HOST_CACHED"),
                (vk::MemoryPropertyFlags::HOST_COHERENT, "HOST_COHERENT"),
            ] {
                if ty.property_flags.contains(set) {
                    flags.push(name);
                }
            }
            lines.push(format!(
                "  type {index}: heap {} ({:.1} GiB) [{}]",
                ty.heap_index,
                heap.size as f64 / (1024.0 * 1024.0 * 1024.0),
                flags.join("|")
            ));
        }
        lines.join("\n")
    }

    pub(crate) fn apple_subgroup_reduction(&self) -> bool {
        // File imports already require an integrated Apple GPU and Vulkan 1.1.
        if !self.external_memory_host {
            return false;
        }
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::builder().push_next(&mut subgroup);
        unsafe {
            self.instance
                .get_physical_device_properties2(self._physical_device, &mut props)
        };
        subgroup.subgroup_size == 32
            && subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::SHUFFLE)
    }

    pub(crate) fn is_apple_integrated(&self) -> bool {
        let properties = unsafe {
            self.instance
                .get_physical_device_properties(self._physical_device)
        };
        properties.vendor_id == 0x106b
            && properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
    }

    pub(crate) fn supports_integer_dot_product(&self) -> bool {
        self.integer_dot_product
    }

    pub fn submission_count(&self) -> u64 {
        self.submission_count.load(Ordering::Relaxed)
    }

    pub fn compute_stats(&self) -> ComputeStats {
        ComputeStats {
            submissions: self.submission_count(),
            static_uploads: self.counters.static_uploads.load(Ordering::Relaxed),
            static_upload_bytes: self.counters.static_upload_bytes.load(Ordering::Relaxed),
            device_upload_fallbacks: self
                .counters
                .device_upload_fallbacks
                .load(Ordering::Relaxed),
            host_write_bytes: self.counters.host_write_bytes.load(Ordering::Relaxed),
            host_read_bytes: self.counters.host_read_bytes.load(Ordering::Relaxed),
            transfer_submissions: self.counters.transfer_submissions.load(Ordering::Relaxed),
            live_allocation_bytes: self.counters.live_allocation_bytes.load(Ordering::Relaxed),
            peak_allocation_bytes: self.counters.peak_allocation_bytes.load(Ordering::Relaxed),
        }
    }

    fn submit_transfer_commands(
        &self,
        submission: &mut CommandSubmission,
    ) -> Result<(), VulkanError> {
        let before = self.submission_count();
        let result = self.submit_commands(submission, self.command_buffer, self.fence);
        self.counters
            .transfer_submissions
            .fetch_add(self.submission_count() - before, Ordering::Relaxed);
        result
    }

    fn count_upload(&self, bytes: usize) {
        self.counters.static_uploads.fetch_add(1, Ordering::Relaxed);
        self.counters
            .static_upload_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Count an upload that wanted device memory and got host memory, and
    /// report the first one in this process.
    fn count_device_upload_fallback(&self, bytes: usize) {
        if self
            .counters
            .device_upload_fallbacks
            .fetch_add(1, Ordering::Relaxed)
            == 0
        {
            eprintln!(
                "[GPU] Device memory is full: a {bytes}-byte upload fell back to host                  memory, so the kernels read it over PCIe. Free device memory to get                  the device's own speed back."
            );
        }
    }

    /// How many uploads wanted device memory and got host memory instead.
    pub(crate) fn device_upload_fallbacks(&self) -> u64 {
        self.counters
            .device_upload_fallbacks
            .load(Ordering::Relaxed)
    }

    fn recover_commands(&self, submission: &mut CommandSubmission) -> Result<(), VulkanError> {
        if submission.shutdown {
            return Err(VulkanError::InitFailed(
                "Vulkan context is shut down".into(),
            ));
        }
        submission.confirm_idle(|| {
            #[cfg(test)]
            {
                self.idle_waits.fetch_add(1, Ordering::Relaxed);
                if self.fail_wait_idle.load(Ordering::Relaxed) {
                    return Err(VulkanError::Timeout);
                }
            }
            // The device may still be running a submission that was made
            // without a fence wait, so this wait **is** device time. The
            // submit trace has to count it: the fence wait alone reads as
            // a fraction of the step, which would make the device look
            // idle when it is busy.
            let t = std::time::Instant::now();
            let result = unsafe { self.device.device_wait_idle() }
                .map_err(|error| VulkanError::InitFailed(error.to_string()));
            if SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
                SUBMIT_TRACE
                    .wait_idle
                    .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            result
        })?;
        for buffer in submission.retired_weights.drain(..) {
            unsafe { self.destroy_buffer(&buffer) };
        }
        Ok(())
    }

    /// Caller holds mutex, from recovery through submission.
    fn begin_commands(
        &self,
        submission: &mut CommandSubmission,
        command: vk::CommandBuffer,
        mark_base: u32,
    ) -> Result<(), VulkanError> {
        self.recover_commands(submission)?;
        let t = std::time::Instant::now();
        unsafe {
            self.device
                .reset_command_buffer(command, vk::CommandBufferResetFlags::RELEASE_RESOURCES)
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            #[cfg(test)]
            self.command_resets.fetch_add(1, Ordering::Relaxed);
            self.device
                .begin_command_buffer(
                    command,
                    &vk::CommandBufferBeginInfo::builder()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|error| VulkanError::InitFailed(error.to_string()))
        }?;
        // Host writes must become visible before the dispatches that consume
        // them, including writes made while this command buffer is recording.
        unsafe { self.host_write_barrier(command) };
        // The marks of this command buffer write into the query pool, so
        // the pool starts without results.
        if let Some(pool) = self.timestamp_pool {
            if crate::vulkan::ops::timestamps_enabled() {
                unsafe {
                    self.device.cmd_reset_query_pool(
                        command,
                        pool,
                        mark_base,
                        self.timestamp_capacity,
                    );
                }
            }
        }
        if SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
            SUBMIT_TRACE
                .reset
                .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    fn submit_commands(
        &self,
        submission: &mut CommandSubmission,
        command: vk::CommandBuffer,
        fence: vk::Fence,
    ) -> Result<(), VulkanError> {
        #[cfg(feature = "vulkan")]
        if ops::dispatch_log_enabled() {
            ops::dispatch_log_new_epoch();
        }
        let t0 = std::time::Instant::now();
        let result = (|| -> Result<(), VulkanError> {
            unsafe {
                self.device
                    .end_command_buffer(command)
                    .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                self.device
                    .reset_fences(std::slice::from_ref(&fence))
                    .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                let submit = vk::SubmitInfo::builder()
                    .command_buffers(std::slice::from_ref(&command))
                    .build();
                // queue_submit can fail without proving no work was accepted.
                submission.submit(|| {
                    let t1 = std::time::Instant::now();
                    unsafe {
                        self.device
                            .queue_submit(self.queue, &[submit], fence)
                            .map_err(submit_error)?;
                    }
                    self.submission_count.fetch_add(1, Ordering::Relaxed);
                    let t2 = std::time::Instant::now();
                    if SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
                        SUBMIT_TRACE
                            .submit
                            .fetch_add(t2.duration_since(t1).as_micros() as u64, Ordering::Relaxed);
                    }
                    // Allow driver JIT, preserving the existing 60-second timeout.
                    unsafe {
                        self.device
                            .wait_for_fences(std::slice::from_ref(&fence), true, 60_000_000_000)
                            .map_err(fence_wait_error)?;
                    }
                    let t3 = std::time::Instant::now();
                    if SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
                        SUBMIT_TRACE
                            .wait
                            .fetch_add(t3.duration_since(t2).as_micros() as u64, Ordering::Relaxed);
                    }
                    // Inject ambiguity after real completion so RED tests can safely
                    // demonstrate a missing recovery/reset guard without hanging GPU work.
                    #[cfg(test)]
                    if self.fail_fence_wait.swap(false, Ordering::Relaxed) {
                        return Err(VulkanError::Timeout);
                    }
                    Ok(())
                })
            }
        })();
        if SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
            SUBMIT_TRACE.count.fetch_add(1, Ordering::Relaxed);
            SUBMIT_TRACE
                .record
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        result
    }

    /// Submit without waiting, for the chain that records the next layer
    /// while the device runs the current one.
    ///
    /// The wait is a separate call there: the host has work to do before
    /// it waits, and the work is what the device overlaps with.
    fn submit_commands_nowait(
        &self,
        submission: &mut CommandSubmission,
        command: vk::CommandBuffer,
        fence: vk::Fence,
    ) -> Result<(), VulkanError> {
        #[cfg(feature = "vulkan")]
        if ops::dispatch_log_enabled() {
            ops::dispatch_log_new_epoch();
        }
        let t0 = std::time::Instant::now();
        let result = (|| -> Result<(), VulkanError> {
            unsafe {
                self.device
                    .end_command_buffer(command)
                    .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                self.device
                    .reset_fences(std::slice::from_ref(&fence))
                    .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                let submit = vk::SubmitInfo::builder()
                    .command_buffers(std::slice::from_ref(&command))
                    .build();
                // queue_submit can fail without proving no work was accepted.
                submission.submit(|| {
                    let t1 = std::time::Instant::now();
                    unsafe {
                        self.device
                            .queue_submit(self.queue, &[submit], fence)
                            .map_err(submit_error)?;
                    }
                    self.submission_count.fetch_add(1, Ordering::Relaxed);
                    let t2 = std::time::Instant::now();
                    if SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
                        SUBMIT_TRACE
                            .submit
                            .fetch_add(t2.duration_since(t1).as_micros() as u64, Ordering::Relaxed);
                    }
                    Ok(())
                })
            }
        })();
        if SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
            SUBMIT_TRACE.count.fetch_add(1, Ordering::Relaxed);
            SUBMIT_TRACE
                .record
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        result
    }

    /// Wait for a submission that was made without waiting.
    fn wait_fence(&self, fence: vk::Fence) -> Result<(), VulkanError> {
        let t = std::time::Instant::now();
        unsafe {
            self.device
                .wait_for_fences(std::slice::from_ref(&fence), true, 60_000_000_000)
                .map_err(fence_wait_error)?;
        }
        if SUBMIT_TRACE_ENABLED.load(Ordering::Relaxed) {
            SUBMIT_TRACE
                .wait
                .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    /// The device's memory heaps, for the record.
    ///
    /// The expert tables are 34.2 GB, and the whole-layer path wants the
    /// attention weights and the states on top of them. Whether that fits
    /// is a question about the heaps, not about the arithmetic.
    #[cfg(feature = "vulkan")]
    pub(crate) fn max_compute_work_group_invocations(&self) -> u32 {
        self.limits.max_compute_work_group_invocations
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn max_compute_shared_memory_size(&self) -> u32 {
        self.limits.max_compute_shared_memory_size
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn min_storage_buffer_offset_alignment(&self) -> u64 {
        self.limits.min_storage_buffer_offset_alignment
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn memory_report(&self) -> String {
        unsafe {
            let properties = self
                .instance
                .get_physical_device_memory_properties(self._physical_device);
            let limits = &self.limits;
            eprintln!(
                "[vulkan limits] maxComputeSharedMemorySize={} maxComputeWorkGroupInvocations={} \
                 maxComputeWorkGroupCount={:?}",
                limits.max_compute_shared_memory_size,
                limits.max_compute_work_group_invocations,
                limits.max_compute_work_group_count
            );
            let mut heaps: Vec<String> = Vec::new();
            for index in 0..properties.memory_heap_count {
                let heap = &properties.memory_heaps[index as usize];
                heaps.push(format!(
                    "heap {index}: {:.1} GB",
                    heap.size as f64 / (1u64 << 30) as f64
                ));
            }
            format!("heaps: {}", heaps.join(", "))
        }
    }

    /// The device's queues, for the record.
    ///
    /// The keep-alive wants a queue of its own: one queue is one stream
    /// of work, and the keep-alive on it queues behind the real work
    /// instead of running beside it.
    #[cfg(feature = "vulkan")]
    pub(crate) fn queue_report(&self) -> String {
        let families: Vec<String> = self
            .queue_families
            .iter()
            .map(|(index, count)| format!("family {index}: {count} queue(s)"))
            .collect();
        format!("queues: {}", families.join(", "))
    }

    /// How many rounds the keep-alive runs.
    ///
    /// The opt-in is `RMI_QWEN4_KEEPALIVE_ROUNDS`; zero turns the
    /// keep-alive off. The default covers about a millisecond, which is
    /// about how long the host is busy with the rest of a layer.
    #[cfg(feature = "vulkan")]
    pub(crate) fn keepalive_rounds() -> u32 {
        static ROUNDS: OnceLock<u32> = OnceLock::new();
        *ROUNDS.get_or_init(|| {
            std::env::var("RMI_QWEN4_KEEPALIVE_ROUNDS")
                .ok()
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(0)
        })
    }

    /// Give the device something to do while the host is busy.
    ///
    /// The work is queued behind whatever the queue is already running,
    /// and the caller does not wait for it: the host goes on to compute
    /// the rest of the layer while the device keeps its clock up. The
    /// caller waits with [`Self::wait_keepalive`] before it needs the
    /// device to be free again.
    ///
    /// The length of the keep-alive is a round count, not a time: the
    /// host measures how long its own work takes and asks for a
    /// keep-alive that covers it.
    #[cfg(feature = "vulkan")]
    pub(crate) fn start_keepalive(&self, rounds: u32) -> Result<(), VulkanError> {
        let mut guard = self
            .keepalive
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan keep-alive mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(self.build_keepalive()?);
        }
        let keepalive = guard.as_mut().expect("the keep-alive was just built");
        unsafe {
            if !keepalive.recorded || keepalive.recorded_rounds != rounds {
                self.device
                    .reset_command_buffer(
                        keepalive.command_buffer,
                        vk::CommandBufferResetFlags::RELEASE_RESOURCES,
                    )
                    .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                self.device
                    .begin_command_buffer(
                        keepalive.command_buffer,
                        &vk::CommandBufferBeginInfo::builder()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                self.device.cmd_bind_pipeline(
                    keepalive.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    keepalive.pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    keepalive.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    keepalive.layout,
                    0,
                    std::slice::from_ref(&keepalive.descriptor_set),
                    &[],
                );
                let push = [rounds, KEEPALIVE_WORDS];
                self.device.cmd_push_constants(
                    keepalive.command_buffer,
                    keepalive.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&push),
                );
                self.device
                    .cmd_dispatch(keepalive.command_buffer, KEEPALIVE_GROUPS, 1, 1);
                self.device
                    .end_command_buffer(keepalive.command_buffer)
                    .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                keepalive.recorded = true;
                keepalive.recorded_rounds = rounds;
            }
            // The same command buffer cannot be pending twice, so a
            // keep-alive that is still running has to end before this one
            // starts. A fence that was never submitted is not signalled,
            // so there is nothing to wait for before the first one.
            if keepalive.submitted {
                match self
                    .device
                    .wait_for_fences(std::slice::from_ref(&keepalive.fence), true, 0)
                {
                    Ok(()) => {}
                    Err(vk::Result::TIMEOUT) => {
                        self.device
                            .wait_for_fences(
                                std::slice::from_ref(&keepalive.fence),
                                true,
                                60_000_000_000,
                            )
                            .map_err(fence_wait_error)?;
                    }
                    Err(error) => {
                        return Err(VulkanError::InitFailed(format!(
                            "fence poll failed: {error}"
                        )));
                    }
                }
            }
            self.device
                .reset_fences(std::slice::from_ref(&keepalive.fence))
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            let submit = vk::SubmitInfo::builder()
                .command_buffers(std::slice::from_ref(&keepalive.command_buffer))
                .build();
            self.device
                .queue_submit(self.keepalive_queue, &[submit], keepalive.fence)
                .map_err(submit_error)?;
            keepalive.submitted = true;
        }
        Ok(())
    }

    /// Wait for the keep-alive to finish.
    #[cfg(feature = "vulkan")]
    pub(crate) fn wait_keepalive(&self) -> Result<(), VulkanError> {
        let guard = self
            .keepalive
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan keep-alive mutex poisoned".into()))?;
        let Some(keepalive) = guard.as_ref() else {
            return Ok(());
        };
        if !keepalive.submitted {
            return Ok(());
        }
        unsafe {
            self.device
                .wait_for_fences(std::slice::from_ref(&keepalive.fence), true, 60_000_000_000)
                .map_err(fence_wait_error)?;
        }
        Ok(())
    }

    /// Build the keep-alive's pipeline, descriptor and scratch buffer.
    #[cfg(feature = "vulkan")]
    fn build_keepalive(&self) -> Result<Keepalive, VulkanError> {
        unsafe {
            let bindings = [storage_binding(0)];
            let descriptor_set_layout = self
                .device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo {
                        s_type: vk::StructureType::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                        p_next: std::ptr::null(),
                        flags: Default::default(),
                        binding_count: 1,
                        p_bindings: bindings.as_ptr(),
                    },
                    None,
                )
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            let push_constant_range = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 8,
            };
            let layout = self
                .device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo {
                        s_type: vk::StructureType::PIPELINE_LAYOUT_CREATE_INFO,
                        p_next: std::ptr::null(),
                        flags: Default::default(),
                        set_layout_count: 1,
                        p_set_layouts: &descriptor_set_layout,
                        push_constant_range_count: 1,
                        p_push_constant_ranges: &push_constant_range,
                    },
                    None,
                )
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            let pool_sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
            }];
            let pool = self
                .device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo {
                        s_type: vk::StructureType::DESCRIPTOR_POOL_CREATE_INFO,
                        p_next: std::ptr::null(),
                        flags: Default::default(),
                        max_sets: 1,
                        pool_size_count: 1,
                        p_pool_sizes: pool_sizes.as_ptr(),
                    },
                    None,
                )
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            let descriptor_set = self
                .device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
                    s_type: vk::StructureType::DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: std::ptr::null(),
                    descriptor_pool: pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &descriptor_set_layout,
                })
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?[0];
            let size = u64::from(KEEPALIVE_WORDS) * 4;
            let buffer = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo {
                        s_type: vk::StructureType::BUFFER_CREATE_INFO,
                        p_next: std::ptr::null(),
                        flags: vk::BufferCreateFlags::empty(),
                        size,
                        usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                        sharing_mode: vk::SharingMode::EXCLUSIVE,
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            let memory_type = self
                .find_memory_type(
                    requirements.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .ok_or(VulkanError::OutOfMemory)?;
            let memory = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo {
                        s_type: vk::StructureType::MEMORY_ALLOCATE_INFO,
                        p_next: std::ptr::null(),
                        allocation_size: requirements.size,
                        memory_type_index: memory_type,
                    },
                    None,
                )
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            let buffer_info = vk::DescriptorBufferInfo {
                buffer,
                offset: 0,
                range: size,
            };
            let mut writes = [vk::WriteDescriptorSet::default()];
            writes[0] = vk::WriteDescriptorSet {
                s_type: vk::StructureType::WRITE_DESCRIPTOR_SET,
                p_next: std::ptr::null(),
                dst_set: descriptor_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                p_buffer_info: &buffer_info,
                p_image_info: std::ptr::null(),
                p_texel_buffer_view: std::ptr::null(),
            };
            self.device.update_descriptor_sets(&writes, &[]);
            let pipeline = self.create_pipeline(layout, KEEPALIVE_SHADER)?;
            let command_buffer = self
                .device
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                    s_type: vk::StructureType::COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: std::ptr::null(),
                    command_pool: self.command_pool,
                    level: vk::CommandBufferLevel::PRIMARY,
                    command_buffer_count: 1,
                })
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?[0];
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            Ok(Keepalive {
                pipeline,
                layout,
                descriptor_set,
                buffer,
                memory,
                command_buffer,
                fence,
                recorded: false,
                recorded_rounds: 0,
                submitted: false,
            })
        }
    }

    /// Run one tiny matmul and wait for it. The driver JITs the compute
    /// pipeline on first dispatch (seconds on Meteor Lake) — absorbing that
    /// here prevents the dispatch watchdog from abandoning the first real
    /// matmul of an inference run.
    pub fn warmup(&self) -> Result<(), VulkanError> {
        let n_in = 32usize;
        let n_out = 32usize;
        let mut weight = vec![1u8; n_out * (n_in / 32) * 34];
        for block in weight.chunks_exact_mut(34) {
            block[..2].copy_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
        }
        let input = vec![1u8; n_in];
        let scales = vec![1.0f32; n_in / 32];
        let mut out = vec![0.0f32; n_out];
        let result = unsafe { self.matmul_q8_0(&weight, &input, &scales, &mut out, n_in, n_out) };
        self.release_cached_weight(&weight);
        result?;
        // Zero inputs accepted a silently dropped dispatch on a broken cloud
        // driver, so the warmup uses ones and expects the sum. The comparison
        // is a tolerance and not an equality: the device reduces in its own
        // order, and a device that is off by a rounding step is healthy,
        // while a dispatch that was dropped (zero) or only partly ran (a
        // fraction of the sum) is not. This check runs in the shared
        // initialization of every Vulkan backend, so a healthy device that
        // differs in the last bit must not take the whole machine's GPU off.
        let expected = n_in as f32;
        let limit = expected.abs() * 1.0e-3 + 1.0e-3;
        if let Some(worst) = out
            .iter()
            .map(|value| (value - expected).abs())
            .filter(|difference| *difference > limit)
            .next()
        {
            return Err(VulkanError::InitFailed(format!(
                "Vulkan warmup did not compute the expected result: expected {expected}, \
                 off by {worst}"
            )));
        }
        Ok(())
    }

    /// Snapshot of the completed-matmul generation; pair with [`Self::wait_for_gen`].
    pub fn current_gen(&self) -> u64 {
        self.completed_gen.load(Ordering::Acquire)
    }

    /// Force-release waiters after a failed matmul (used with `mark_gpu_broken`).
    pub fn release_gen(&self) {
        self.completed_gen
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// Block until the completed-matmul generation reaches `gen` (or the GPU
    /// is marked broken, releasing the waiters to the CPU fallback).
    pub fn wait_for_gen(&self, gen: u64) {
        loop {
            if self.completed_gen.load(Ordering::Acquire) >= gen {
                return;
            }
            if GPU_BROKEN.load(Ordering::Relaxed) {
                return;
            }
            std::hint::spin_loop();
        }
    }

    /// True once `matmul_q8_0` succeeded at least once (smoke-tested pipeline).
    pub unsafe fn matmul_q8_0(
        &self,
        weight: &[u8],
        input_q8: &[u8],
        input_scales: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
    ) -> Result<(), VulkanError> {
        let mut submission = self
            .mutex
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan command mutex poisoned".into()))?;
        let blocks_per_row = n_in / 32;
        debug_assert_eq!(weight.len(), n_out * blocks_per_row * 34);
        debug_assert_eq!(input_q8.len(), n_in);
        debug_assert_eq!(input_scales.len(), blocks_per_row);
        debug_assert_eq!(output.len(), n_out);
        self.begin_commands(&mut submission, self.command_buffer, 0)?;

        // 1. Weight buffer: cache by (ptr, len); upload on first sight.
        let weight_buffer = self.weight_for(weight)?;

        // 2. Persistent I/O buffers: grow if this matmul is bigger than before.
        let mut io = self.io_state.lock().unwrap();
        let input_buffer = self.ensure_buffer(&mut io.input_q8, input_q8.len())?;
        let scale_buffer = self.ensure_buffer(&mut io.scales, input_scales.len() * 4)?;
        let output_buffer = self.ensure_buffer(&mut io.output, output.len() * 4)?;

        // 3. Stage inputs into the persistently mapped buffers.
        let in_map = input_buffer.mapped;
        std::ptr::copy_nonoverlapping(input_q8.as_ptr(), in_map, input_q8.len());
        let scale_map = scale_buffer.mapped as *mut f32;
        std::ptr::copy_nonoverlapping(input_scales.as_ptr(), scale_map, input_scales.len());
        self.counters.host_write_bytes.fetch_add(
            (input_q8.len() + input_scales.len() * 4) as u64,
            Ordering::Relaxed,
        );

        // 4. Bind and dispatch.
        self.update_descriptor_sets(
            weight_buffer.buffer,
            input_buffer.buffer,
            scale_buffer.buffer,
            output_buffer.buffer,
        )?;

        self.device.cmd_bind_pipeline(
            self.command_buffer,
            vk::PipelineBindPoint::COMPUTE,
            self.pipeline,
        );
        self.device.cmd_bind_descriptor_sets(
            self.command_buffer,
            vk::PipelineBindPoint::COMPUTE,
            self.pipeline_layout,
            0,
            &[self.descriptor_set],
            &[],
        );

        // dims = [reduction_mode, n_out, blocks_per_row, row_stride_bytes]; the shader
        // addresses `weight` with byte offsets extracted from u32 words.
        let push_constants: [u32; 4] = [
            ops::q8_dot_mode(),
            n_out as u32,
            blocks_per_row as u32,
            (blocks_per_row * 34) as u32,
        ];
        self.device.cmd_push_constants(
            self.command_buffer,
            self.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::cast_slice(&push_constants),
        );
        let (groups_x, groups_y) = dispatch_grid(n_out.div_ceil(64), &self.limits)?;
        self.device
            .cmd_dispatch(self.command_buffer, groups_x, groups_y, 1);

        self.submit_commands(&mut submission, self.command_buffer, self.fence)?;
        self.completed_gen
            .fetch_add(1, std::sync::atomic::Ordering::Release);

        // 5. Read results out of the persistently mapped output buffer.
        let out_map = output_buffer.mapped as *const f32;
        std::ptr::copy_nonoverlapping(out_map, output.as_mut_ptr(), n_out);
        self.counters
            .host_read_bytes
            .fetch_add((n_out * 4) as u64, Ordering::Relaxed);

        Ok(())
    }

    // ---- buffer helpers -------------------------------------------------

    // `slot` lives in the mutex-guarded IoState, so &mut here does not
    // alias `&self` buffers.
    unsafe fn ensure_buffer(
        &self,
        slot: &mut Option<GpuBuffer>,
        size: usize,
    ) -> Result<GpuBuffer, VulkanError> {
        if slot.as_ref().is_some_and(|b| b.size as usize >= size) {
            return Ok(*slot.as_ref().unwrap());
        }
        // Grow: round up to the next MiB to amortize reallocation.
        let new_size = size.next_power_of_two().max(1 << 20) as u64;
        if let Some(old) = slot.take() {
            self.destroy_buffer(&old);
        }
        let buf = self.alloc_persistently_mapped(new_size)?;
        *slot = Some(buf);
        Ok(*slot.as_ref().unwrap())
    }

    pub(crate) fn release_cached_weight(&self, weight: &[u8]) {
        // A later model may reuse this address for different weights.
        if let Ok(mut submission) = self.mutex.lock() {
            if let Ok(mut cache) = self.weight_cache.lock() {
                if let Some(buffer) = cache.remove(&(weight.as_ptr() as usize, weight.len())) {
                    submission.retired_weights.push(buffer);
                }
            }
            // Evict the expired host key even if GPU completion cannot be confirmed.
            let _ = self.recover_commands(&mut submission);
        }
    }

    unsafe fn weight_for(&self, weight: &[u8]) -> Result<GpuBuffer, VulkanError> {
        let key = (weight.as_ptr() as usize, weight.len());
        if let Some(buf) = self.weight_cache.lock().unwrap().get(&key) {
            return Ok(*buf);
        }
        // +16 bytes of zero padding: the shader's speculative second-word load
        // for the last block of the last row can read one word past the tensor.
        let size = weight
            .len()
            .checked_add(19)
            .ok_or(VulkanError::OutOfMemory)?
            & !3;
        // Legacy matvec already holds the command mutex and has begun recording.
        // Use a mapped VRAM upload here rather than submitting nested transfers.
        // The CPU only writes these immutable weights; it never reads them back.
        let buf = if self.is_discrete() {
            match self.alloc_buffer(
                size as u64,
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::empty(),
                true,
            ) {
                Ok(buffer) => buffer,
                Err(VulkanError::OutOfMemory) => self.alloc_persistently_mapped(size as u64)?,
                Err(error) => return Err(error),
            }
        } else {
            self.alloc_persistently_mapped(size as u64)?
        };
        std::ptr::copy_nonoverlapping(weight.as_ptr(), buf.mapped, weight.len());
        std::ptr::write_bytes(buf.mapped.add(weight.len()), 0, size - weight.len());
        self.count_upload(weight.len());
        self.weight_cache.lock().unwrap().insert(key, buf);
        Ok(*self.weight_cache.lock().unwrap().get(&key).unwrap())
    }

    unsafe fn alloc_persistently_mapped(&self, size: u64) -> Result<GpuBuffer, VulkanError> {
        self.alloc_buffer(
            size,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
            true,
        )
    }

    pub(crate) unsafe fn alloc_buffer(
        &self,
        size: u64,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
        map: bool,
    ) -> Result<GpuBuffer, VulkanError> {
        let t0 = std::time::Instant::now();
        let buffer = self
            .device
            .create_buffer(
                &vk::BufferCreateInfo {
                    s_type: vk::StructureType::BUFFER_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: Default::default(),
                    size,
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    queue_family_index_count: 0,
                    p_queue_family_indices: std::ptr::null(),
                },
                None,
            )
            .map_err(|e| VulkanError::InitFailed(e.to_string()))?;
        let t_create = t0.elapsed().as_micros();

        let mem_reqs = self.device.get_buffer_memory_requirements(buffer);
        let Some(mem_type) = self
            .find_memory_type(mem_reqs.memory_type_bits, required | preferred)
            .or_else(|| self.find_memory_type(mem_reqs.memory_type_bits, required))
        else {
            self.device.destroy_buffer(buffer, None);
            return Err(VulkanError::OutOfMemory);
        };

        let t1 = std::time::Instant::now();
        let memory = match self.device.allocate_memory(
            &vk::MemoryAllocateInfo {
                s_type: vk::StructureType::MEMORY_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                allocation_size: mem_reqs.size,
                memory_type_index: mem_type,
            },
            None,
        ) {
            Ok(memory) => memory,
            Err(_) => {
                self.device.destroy_buffer(buffer, None);
                return Err(VulkanError::OutOfMemory);
            }
        };
        let t_alloc_mem = t1.elapsed().as_micros();

        if let Err(error) = self.device.bind_buffer_memory(buffer, memory, 0) {
            self.device.destroy_buffer(buffer, None);
            self.device.free_memory(memory, None);
            return Err(VulkanError::InitFailed(error.to_string()));
        }

        let t2 = std::time::Instant::now();
        let mapped = if map {
            match self
                .device
                .map_memory(memory, 0, mem_reqs.size, vk::MemoryMapFlags::empty())
            {
                Ok(mapped) => mapped as *mut u8,
                Err(_) => {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                    return Err(VulkanError::OutOfMemory);
                }
            }
        } else {
            std::ptr::null_mut()
        };
        let t_map = t2.elapsed().as_micros();
        if std::env::var_os("RMI_UPLOAD_TRACE").is_some() {
            eprintln!(
                "[alloc] {:.1} MB type={mem_type}: create {t_create} us, allocate_memory \
                 {t_alloc_mem} us, map {t_map} us",
                size as f64 / 1e6
            );
        }

        self.count_allocation(mem_reqs.size);
        Ok(GpuBuffer {
            buffer,
            memory,
            size,
            allocation_bytes: mem_reqs.size,
            mapped,
        })
    }

    fn count_allocation(&self, bytes: u64) {
        let live = self
            .counters
            .live_allocation_bytes
            .fetch_add(bytes, Ordering::Relaxed)
            + bytes;
        self.counters
            .peak_allocation_bytes
            .fetch_max(live, Ordering::Relaxed);
    }

    pub(crate) unsafe fn destroy_buffer(&self, buf: &GpuBuffer) {
        self.counters
            .live_allocation_bytes
            .fetch_sub(buf.allocation_bytes, Ordering::Relaxed);
        if !buf.mapped.is_null() {
            self.device.unmap_memory(buf.memory);
        }
        self.device.destroy_buffer(buf.buffer, None);
        self.device.free_memory(buf.memory, None);
    }

    /// On error the caller must retain/leak these owned handles, never destroy
    /// them while commands may still refer to them. Caller must not hold mutex.
    pub(crate) unsafe fn destroy_completed_buffers<'a>(
        &self,
        buffers: impl IntoIterator<Item = &'a GpuBuffer>,
    ) -> Result<(), VulkanError> {
        let mut submission = self
            .mutex
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan command mutex poisoned".into()))?;
        self.recover_commands(&mut submission)?;
        for buffer in buffers {
            self.destroy_buffer(buffer);
        }
        Ok(())
    }

    /// The operator pipelines, compiled once for this device.
    ///
    /// Sharing them removes the per-arena cost of compiling every shader
    /// again, which the denoiser paid for each of its hundred odd
    /// projections per step.
    pub(crate) fn operator_pipelines(&self) -> Result<Vec<vk::Pipeline>, VulkanError> {
        let mut cached = self
            .operator_pipelines
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan pipeline cache poisoned".into()))?;
        if let Some(pipelines) = cached.as_ref() {
            return Ok(pipelines.clone());
        }
        let pipelines = crate::vulkan::ops::build_operator_pipelines(self)?;
        *cached = Some(pipelines.clone());
        Ok(pipelines)
    }

    /// Whether the device built the tiled weight-only Q4_K kernel.
    pub(crate) fn tiled_q4_k_compiled(&self) -> bool {
        self.tiled_q4_k_compiled
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the device built the wide-chunk F32 projection.
    pub(crate) fn f32_small_wide_compiled(&self) -> bool {
        self.f32_small_wide_compiled
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record whether the device built the wide-chunk F32 projection.
    pub(crate) fn set_f32_small_wide_compiled(&self, compiled: bool) {
        self.f32_small_wide_compiled
            .store(compiled, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record whether the device built the tiled weight-only Q4_K kernel.
    pub(crate) fn set_tiled_q4_k_compiled(&self, compiled: bool) {
        self.tiled_q4_k_compiled
            .store(compiled, std::sync::atomic::Ordering::Relaxed);
    }

    /// Force the host side cache of a mapped range out to the device.
    ///
    /// The arena and the weight uploads are plain copies into mapped memory.
    /// The memory is host coherent, so a barrier alone is supposed to order
    /// them, and the barrier in begin_commands does. A tiled kernel reads
    /// those regions within microseconds of the copy though, so the copy is
    /// flushed as well rather than relying on that barrier alone.
    pub(crate) unsafe fn flush_mapped(
        &self,
        buffer: GpuBuffer,
        offset: u64,
        size: u64,
    ) -> Result<(), VulkanError> {
        if size == 0 {
            return Ok(());
        }
        let range = buffer.mapped_range(offset, size, self.limits.non_coherent_atom_size)?;
        self.device
            .flush_mapped_memory_ranges(&[range])
            .map_err(|error| VulkanError::InitFailed(error.to_string()))
    }

    /// Drop the host side cache of a mapped range so the device writes it
    /// holds become visible to the host.
    ///
    /// The result region is read straight out of the mapping. The memory is
    /// host coherent, so the fence wait is supposed to be enough, but the
    /// range is invalidated as well so the read does not depend on that.
    pub(crate) unsafe fn invalidate_mapped(
        &self,
        buffer: GpuBuffer,
        offset: u64,
        size: u64,
    ) -> Result<(), VulkanError> {
        if size == 0 {
            return Ok(());
        }
        let range = buffer.mapped_range(offset, size, self.limits.non_coherent_atom_size)?;
        self.device
            .invalidate_mapped_memory_ranges(&[range])
            .map_err(|error| VulkanError::InitFailed(error.to_string()))
    }

    pub(crate) unsafe fn upload_static(&self, data: &[u8]) -> Result<GpuBuffer, VulkanError> {
        let size = data
            .len()
            .checked_add(19)
            .and_then(|size| u64::try_from(size & !3).ok())
            .ok_or(VulkanError::OutOfMemory)?;
        let buffer = self.alloc_persistently_mapped(size)?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.mapped, data.len());
        std::ptr::write_bytes(buffer.mapped.add(data.len()), 0, size as usize - data.len());
        self.flush_mapped(buffer, 0, data.len() as u64)?;
        self.count_upload(data.len());
        Ok(buffer)
    }

    /// Upload bytes that are produced in place.
    ///
    /// A caller that has to rewrite the bytes anyway -- the transposed Q8_0
    /// layout -- can write them straight into the device buffer instead of
    /// staging them in a second buffer and copying that over.
    pub(crate) unsafe fn upload_static_filled(
        &self,
        size: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<GpuBuffer, VulkanError> {
        let padded = size
            .checked_add(19)
            .and_then(|size| u64::try_from(size & !3).ok())
            .ok_or(VulkanError::OutOfMemory)?;
        let buffer = self.alloc_persistently_mapped(padded)?;
        let mapped = buffer.mapped;
        // SAFETY: the mapping covers `padded` bytes and the buffer is not
        // in use yet.
        fill(std::slice::from_raw_parts_mut(mapped, size));
        std::ptr::write_bytes(mapped.add(size), 0, padded as usize - size);
        self.flush_mapped(buffer, 0, size as u64)?;
        self.count_upload(size);
        Ok(buffer)
    }

    /// Keep discrete GPU weights in VRAM; mutable host buffers still use
    /// upload_static. Caller must not hold the command mutex.
    /// The external memory functions, when the device has the extension.
    ///
    /// The extension lets the device take a file's descriptor, so a model
    /// file can be read by the device without being copied into it.
    pub(crate) fn external_memory_fd(&self) -> Option<ash::extensions::khr::ExternalMemoryFd> {
        if !self.external_memory_fd {
            return None;
        }
        Some(ash::extensions::khr::ExternalMemoryFd::new(
            &self.instance,
            &self.device,
        ))
    }

    pub(crate) unsafe fn upload_device_static(
        &self,
        data: &[u8],
    ) -> Result<GpuBuffer, VulkanError> {
        self.upload_device_static_filled(data.len(), |bytes| bytes.copy_from_slice(data))
    }

    /// Upload a Q8_0 matrix in the flat device layout.
    ///
    /// The layout puts the quantized values of a row in one run and the
    /// scales of the row in a second run, so a warp can walk a row as one
    /// stream. The bytes are written straight into the device buffer, so
    /// the layout costs no second copy of the weight.
    pub(crate) unsafe fn upload_flat_q8_0(
        &self,
        weight: &[u8],
        n_in: usize,
        n_out: usize,
    ) -> Result<GpuBuffer, VulkanError> {
        let size = crate::vulkan::q8_layout::flat_size(n_in, n_out);
        if !self.is_discrete() {
            let padded = size.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
            let t_alloc = std::time::Instant::now();
            let buffer = self.alloc_persistently_mapped(padded as u64)?;
            let alloc_us = t_alloc.elapsed().as_micros();
            let target = buffer.mapped as usize;
            let threads = PARALLEL_UPLOAD_THREADS;
            let rows = n_out.div_ceil(threads).max(1);
            let t_copy = std::time::Instant::now();
            std::thread::scope(|scope| {
                let mut first = 0usize;
                while first < n_out {
                    let last = (first + rows).min(n_out);
                    let base = target;
                    scope.spawn(move || {
                        let destination = std::slice::from_raw_parts_mut(base as *mut u8, size);
                        crate::vulkan::q8_layout::flatten_q8_0_rows_into(
                            destination,
                            weight,
                            n_in,
                            n_out,
                            first,
                            last,
                        );
                    });
                    first = last;
                }
            });
            let copy_us = t_copy.elapsed().as_micros();
            let t_flush = std::time::Instant::now();
            self.flush_mapped(buffer, 0, size as u64)?;
            let flush_us = t_flush.elapsed().as_micros();
            if std::env::var_os("RMI_UPLOAD_TRACE").is_some() {
                eprintln!(
                    "[upload flat] {:.1} MB: alloc {alloc_us} us, copy {copy_us} us, flush {flush_us} us",
                    size as f64 / 1e6
                );
            }
            self.count_upload(size);
            return Ok(buffer);
        }
        let mut packed = vec![0u8; size];
        crate::vulkan::q8_layout::flatten_q8_0_rows_into(
            &mut packed,
            weight,
            n_in,
            n_out,
            0,
            n_out,
        );
        self.upload_device_static(&packed)
    }

    /// Same as [`upload_device_static`], but the copy runs on several threads.
    ///
    /// The copy into a freshly mapped device allocation is bound by the
    /// page faults, not by the memory: every page of the destination is
    /// faulted in when it is written. Several threads fault their own
    /// pages, so the upload of the expert tables does not have to be one
    /// thread's worth of faults in a row.
    pub(crate) unsafe fn upload_device_static_parallel(
        &self,
        data: &[u8],
    ) -> Result<GpuBuffer, VulkanError> {
        let size = data.len();
        if size < PARALLEL_UPLOAD_MINIMUM {
            return self.upload_device_static(data);
        }
        if !self.is_discrete() {
            let padded = size.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
            let buffer = self.alloc_persistently_mapped(padded as u64)?;
            // The mapping is process-wide and the chunks do not overlap,
            // so the copy is safe to split.
            let target = buffer.mapped as usize;
            let threads = PARALLEL_UPLOAD_THREADS;
            let chunk = size.div_ceil(threads);
            std::thread::scope(|scope| {
                let mut start = 0usize;
                while start < size {
                    let end = (start + chunk).min(size);
                    let source = &data[start..end];
                    let offset = start;
                    let base = target;
                    scope.spawn(move || {
                        let destination = (base + offset) as *mut u8;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                source.as_ptr(),
                                destination,
                                source.len(),
                            );
                        }
                    });
                    start = end;
                }
            });
            std::ptr::write_bytes(buffer.mapped.add(size), 0, padded - size);
            self.flush_mapped(buffer, 0, size as u64)?;
            self.count_upload(size);
            return Ok(buffer);
        }
        self.upload_device_static(data)
    }

    /// Allocate the device memory of a Q8_0 matrix in the flat layout.
    ///
    /// The allocation is the expensive half of the upload: the driver
    /// commits the memory when it is allocated -- 16 GB/s on the aarch64
    /// box -- while the copy into it runs at 50 GB/s. The two are split
    /// here so that the copy can run against the allocation of the next
    /// weight; see [`UploadCopier`].
    ///
    /// The buffer holds the flat layout of an `n_in` by `n_out` matrix.
    pub(crate) unsafe fn alloc_flat_q8_0(
        &self,
        n_in: usize,
        n_out: usize,
    ) -> Result<GpuBuffer, VulkanError> {
        let size = crate::vulkan::q8_layout::flat_size(n_in, n_out);
        let padded = size.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
        self.alloc_persistently_mapped(padded as u64)
    }

    /// Write a Q8_0 matrix into a buffer allocated by [`alloc_flat_q8_0`].
    ///
    /// The layout puts the quantized values of a row in one run and the
    /// scales of the row in a second run, so a warp can walk a row as one
    /// stream. The bytes are written straight into the device buffer, so
    /// the layout costs no second copy of the weight.
    pub(crate) unsafe fn copy_flat_q8_0_into(
        &self,
        address: usize,
        weight: &[u8],
        n_in: usize,
        n_out: usize,
    ) {
        let size = crate::vulkan::q8_layout::flat_size(n_in, n_out);
        let threads = PARALLEL_UPLOAD_THREADS;
        let rows = n_out.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            let mut first = 0usize;
            while first < n_out {
                let last = (first + rows).min(n_out);
                scope.spawn(move || {
                    let destination = std::slice::from_raw_parts_mut(address as *mut u8, size);
                    crate::vulkan::q8_layout::flatten_q8_0_rows_into(
                        destination,
                        weight,
                        n_in,
                        n_out,
                        first,
                        last,
                    );
                });
                first = last;
            }
        });
    }

    /// Allocate the device memory of a weight, without copying into it.
    ///
    /// The size is padded so that a final packed load may read the
    /// surrounding word.
    pub(crate) unsafe fn alloc_device_static(&self, size: usize) -> Result<GpuBuffer, VulkanError> {
        let padded = size.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
        self.alloc_persistently_mapped(padded as u64)
    }

    /// Copy bytes into a mapped device buffer, over several threads.
    ///
    /// The copy is bound by the page faults of the destination, and
    /// several threads fault their own pages, so the copy of one weight
    /// does not have to be one thread's worth of faults in a row.
    ///
    /// The bytes past the end of the weight are cleared, because a final
    /// packed load may read the surrounding word.
    pub(crate) unsafe fn copy_bytes_into(&self, address: usize, bytes: &[u8], padded: usize) {
        let size = bytes.len();
        let threads = PARALLEL_UPLOAD_THREADS;
        let chunk = size.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            let mut start = 0usize;
            while start < size {
                let end = (start + chunk).min(size);
                let source = &bytes[start..end];
                let offset = start;
                scope.spawn(move || {
                    let destination = (address + offset) as *mut u8;
                    std::ptr::copy_nonoverlapping(source.as_ptr(), destination, source.len());
                });
                start = end;
            }
        });
        if padded > size {
            std::ptr::write_bytes((address + size) as *mut u8, 0, padded - size);
        }
    }

    /// The size a weight's device memory is padded to.
    pub(crate) fn padded_size(size: usize) -> usize {
        size.checked_add(19).unwrap_or(usize::MAX) & !3
    }

    /// Same as [`upload_device_static`] for bytes that are produced in place.
    ///
    /// The transposed Q8_0 layout is written straight into the staging
    /// buffer instead of a second host copy.
    pub(crate) unsafe fn upload_device_static_filled(
        &self,
        size: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<GpuBuffer, VulkanError> {
        let mut staging = None;
        let buffer = self.upload_device_static_filled_staged(&mut staging, size, fill)?;
        if let Some(staging) = staging {
            // A one-shot upload does not reuse the staging buffer.
            self.destroy_buffer(&staging);
        }
        Ok(buffer)
    }

    /// Upload a device-local buffer through a caller-owned staging buffer.
    ///
    /// The staging buffer is taken from `staging` and handed back once the
    /// copy has completed, so an owner that uploads many weights pays one
    /// allocation instead of one per weight. The owner releases the slot
    /// together with the weights it staged: a staging buffer must never
    /// outlive the context it was allocated from.
    pub(crate) unsafe fn upload_device_static_staged(
        &self,
        staging: &mut Option<GpuBuffer>,
        data: &[u8],
    ) -> Result<GpuBuffer, VulkanError> {
        self.upload_device_static_filled_staged(staging, data.len(), |bytes| {
            bytes.copy_from_slice(data)
        })
    }

    /// Same as [`upload_device_static_staged`] for bytes that are produced in
    /// place.
    ///
    /// The transposed Q8_0 layout is written straight into the staging
    /// buffer instead of a second host copy.
    pub(crate) unsafe fn upload_device_static_filled_staged(
        &self,
        staging: &mut Option<GpuBuffer>,
        size: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<GpuBuffer, VulkanError> {
        if !self.is_discrete() {
            let padded = size.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
            let buffer = self.alloc_persistently_mapped(padded as u64)?;
            fill(std::slice::from_raw_parts_mut(buffer.mapped, size));
            std::ptr::write_bytes(buffer.mapped.add(size), 0, padded - size);
            self.flush_mapped(buffer, 0, size as u64)?;
            self.count_upload(size);
            return Ok(buffer);
        }
        let padded = size.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
        let staging_buffer = self.take_staging_buffer(staging, padded as u64)?;
        fill(std::slice::from_raw_parts_mut(staging_buffer.mapped, size));
        std::ptr::write_bytes(staging_buffer.mapped.add(size), 0, padded - size);
        let buffer = match self.alloc_device_buffer(padded) {
            Ok(buffer) => buffer,
            Err(VulkanError::OutOfMemory) => {
                // A full VRAM heap must preserve the shared-memory fallback.
                // The staging buffer becomes the device buffer, so it must not
                // go back into the slot.
                //
                // The fallback is silent by nature, and a silent fallback is
                // how a probe ends up measuring PCIe and calling it the
                // kernel: the numbers look exactly the same. So it is counted,
                // and the first one in a process says so.
                self.count_device_upload_fallback(size);
                self.count_upload(size);
                return Ok(staging_buffer);
            }
            Err(error) => {
                self.destroy_buffer(&staging_buffer);
                return Err(error);
            }
        };
        let result = (|| {
            let mut submission = self
                .mutex
                .lock()
                .map_err(|_| VulkanError::InitFailed("Vulkan command mutex poisoned".into()))?;
            self.begin_commands(&mut submission, self.command_buffer, 0)?;
            self.record_buffer_copy(
                self.command_buffer,
                staging_buffer,
                buffer,
                0,
                0,
                padded as u64,
            );
            self.submit_transfer_commands(&mut submission)
        })();
        if let Err(error) = result {
            // A failed fence wait does not prove these buffers are idle.
            let _ = self.destroy_completed_buffers([&staging_buffer, &buffer]);
            return Err(error);
        }
        *staging = Some(staging_buffer);
        self.count_upload(size);
        Ok(buffer)
    }

    /// Take the staging buffer for one upload.
    ///
    /// The slot's buffer is reused when it is large enough; a buffer that
    /// grew too small is released and a larger one is allocated.
    unsafe fn take_staging_buffer(
        &self,
        staging: &mut Option<GpuBuffer>,
        size: u64,
    ) -> Result<GpuBuffer, VulkanError> {
        if let Some(buffer) = staging.take() {
            if buffer.size >= size {
                return Ok(buffer);
            }
            self.destroy_buffer(&buffer);
        }
        self.alloc_persistently_mapped(size.max(16))
    }

    pub(crate) fn is_discrete(&self) -> bool {
        unsafe {
            self.instance
                .get_physical_device_properties(self._physical_device)
        }
        .device_type
            == vk::PhysicalDeviceType::DISCRETE_GPU
    }

    pub(crate) fn dense_resident_batch_layers(&self, packed_projections: bool) -> usize {
        let properties = unsafe {
            self.instance
                .get_physical_device_properties(self._physical_device)
        };
        // Limit long recordings on other drivers and bound packed matmul work.
        if properties.vendor_id == 0x106b && !packed_projections {
            usize::MAX
        } else {
            8
        }
    }

    pub(crate) fn moe_experts_per_submission(&self) -> usize {
        let properties = unsafe {
            self.instance
                .get_physical_device_properties(self._physical_device)
        };
        // shortcut: nine-expert batches are validated on M3 Max/RADV NAVI31; keep other vendors at two until tested.
        match properties.vendor_id {
            0x1002 | 0x106b => 9,
            _ => 2,
        }
    }

    unsafe fn alloc_device_buffer(&self, size: usize) -> Result<GpuBuffer, VulkanError> {
        self.alloc_buffer(
            u64::try_from(size).map_err(|_| VulkanError::OutOfMemory)?,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
            false,
        )
    }

    /// Allocate and initialise an operator arena. UMA keeps host-visible
    /// memory: forcing Intel's small stolen-memory heap can exhaust it.
    pub(crate) unsafe fn allocate_operator_arena(
        &self,
        size: usize,
        device_local: bool,
    ) -> Result<(GpuBuffer, Option<GpuBuffer>), VulkanError> {
        let host = self.allocate_session_buffer(size)?;
        std::ptr::write_bytes(host.mapped, 0, size);
        if !device_local || !self.is_discrete() {
            return Ok((host, None));
        }
        let arena = match self.alloc_device_buffer(size) {
            Ok(arena) => arena,
            Err(VulkanError::OutOfMemory) => {
                eprintln!("[GPU] Device arena unavailable; using host memory");
                return Ok((host, None));
            }
            Err(error) => {
                self.destroy_buffer(&host);
                return Err(error);
            }
        };
        let result = (|| {
            let mut submission = self
                .mutex
                .lock()
                .map_err(|_| VulkanError::InitFailed("Vulkan command mutex poisoned".into()))?;
            self.begin_commands(&mut submission, self.command_buffer, 0)?;
            self.record_buffer_copy(self.command_buffer, host, arena, 0, 0, size as u64);
            self.submit_transfer_commands(&mut submission)
        })();
        if let Err(error) = result {
            let _ = self.destroy_completed_buffers([&host, &arena]);
            return Err(error);
        }
        Ok((arena, Some(host)))
    }

    /// The resident dense graph writes each region before consuming it. On
    /// discrete GPUs only the embedding, RoPE table and logits need staging.
    pub(crate) unsafe fn allocate_resident_arena(
        &self,
        size: usize,
        staging_size: usize,
    ) -> Result<(GpuBuffer, Option<GpuBuffer>), VulkanError> {
        if !self.is_discrete() {
            return self.allocate_operator_arena(size, false);
        }
        let arena = self.alloc_device_buffer(size)?;
        match self.allocate_session_buffer(staging_size) {
            Ok(staging) => Ok((arena, Some(staging))),
            Err(error) => {
                self.destroy_buffer(&arena);
                Err(error)
            }
        }
    }

    /// Caller holds the command mutex; ranges are aligned and in bounds.
    /// The copy of a region a shader wrote, with a leaner edge.
    ///
    /// The general copy waits for the host stage as well, because the
    /// host may have written the staging buffer a moment earlier. Here the
    /// source was written by a shader earlier in the same command buffer
    /// and the host's writes are already visible -- the submission makes
    /// them visible -- so the edge only has to wait for the compute
    /// stage.
    pub(crate) unsafe fn record_buffer_copy_device(
        &self,
        command: vk::CommandBuffer,
        source: GpuBuffer,
        target: GpuBuffer,
        source_offset: u64,
        target_offset: u64,
        size: u64,
    ) {
        let before = vk::MemoryBarrier::builder()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        self.device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&before),
            &[],
            &[],
        );
        self.device.cmd_copy_buffer(
            command,
            source.buffer,
            target.buffer,
            &[vk::BufferCopy {
                src_offset: source_offset,
                dst_offset: target_offset,
                size,
            }],
        );
        let after = vk::MemoryBarrier::builder()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        self.device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&after),
            &[],
            &[],
        );
    }

    pub(crate) unsafe fn record_buffer_copy(
        &self,
        command: vk::CommandBuffer,
        source: GpuBuffer,
        target: GpuBuffer,
        source_offset: u64,
        target_offset: u64,
        size: u64,
    ) {
        let before = vk::MemoryBarrier::builder()
            .src_access_mask(
                vk::AccessFlags::HOST_WRITE
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        self.device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::HOST
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&before),
            &[],
            &[],
        );
        self.device.cmd_copy_buffer(
            command,
            source.buffer,
            target.buffer,
            &[vk::BufferCopy {
                src_offset: source_offset,
                dst_offset: target_offset,
                size,
            }],
        );
        let after = vk::MemoryBarrier::builder()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::HOST_READ
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE,
            );
        self.device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&after),
            &[],
            &[],
        );
    }

    pub(crate) unsafe fn allocate_session_buffer(
        &self,
        size: usize,
    ) -> Result<GpuBuffer, VulkanError> {
        let size = u64::try_from(size).map_err(|_| VulkanError::OutOfMemory)?;
        self.alloc_persistently_mapped(size.max(16))
    }

    pub(crate) fn create_pipeline(
        &self,
        pipeline_layout: vk::PipelineLayout,
        shader: &[u8],
    ) -> Result<vk::Pipeline, VulkanError> {
        Self::create_pipeline_for_device(&self.device, pipeline_layout, shader)
    }

    /// Order this submission's host writes against the device reads them.
    ///
    /// The arena is mapped host memory that the CPU writes directly
    /// (`write_f32`) and the shaders read from the same allocation, so every
    /// submission that follows a host write needs a HOST -> COMPUTE barrier
    /// rather than a shader-only one. Without it the two are only ordered by
    /// luck: the one-token-per-weight kernel took ~700 ms per dispatch, which
    /// gave the write time to become visible, while the register-tiled kernel
    /// finished in ~64 ms and read the activation region while the host store
    /// was still not visible. That showed up as the same seed producing
    /// different images, and only at sizes where the arena no longer fits in
    /// cache -- 256x256 reproduced exactly, 512x512 did not.
    pub(crate) unsafe fn host_write_barrier(&self, command: vk::CommandBuffer) {
        let barrier = vk::MemoryBarrier::builder()
            .src_access_mask(vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        self.device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&barrier),
            &[],
            &[],
        );
    }

    pub(crate) unsafe fn compute_barrier(&self, command: vk::CommandBuffer) {
        let barrier = vk::MemoryBarrier::builder()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        self.device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&barrier),
            &[],
            &[],
        );
    }

    /// A barrier scoped to one range of one buffer.
    ///
    /// The global barrier waits for every shader write on the device; this
    /// one waits only for the writes to `offset..offset+size` of `buffer`.
    pub(crate) unsafe fn compute_barrier_range(
        &self,
        command: vk::CommandBuffer,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) {
        let barrier = vk::BufferMemoryBarrier::builder()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .offset(offset)
            .size(size)
            .build();
        self.device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::BY_REGION,
            &[],
            std::slice::from_ref(&barrier),
            &[],
        );
    }

    /// Make the device's writes visible to the host.
    ///
    /// The host reads a mapped arena straight out of its mapping, and the
    /// device wrote it. A fence wait alone leaves the write in the device's
    /// cache on a device whose host memory is cached on the device side too,
    /// and the host then reads the previous contents of the range it asked
    /// for. The barrier says the writes reach the host.
    pub(crate) unsafe fn host_read_barrier(&self, command: vk::CommandBuffer) {
        let barrier = vk::MemoryBarrier::builder()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .build();
        self.device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&barrier),
            &[],
            &[],
        );
    }

    fn create_instance(
        entry: &ash::Entry,
    ) -> Result<
        (
            ash::Instance,
            u32,
            bool,
            Option<(ash::extensions::ext::DebugUtils, vk::DebugUtilsMessengerEXT)>,
        ),
        VulkanError,
    > {
        let loader_version = entry
            .try_enumerate_instance_version()
            .map_err(|error| VulkanError::InitFailed(error.to_string()))?
            .unwrap_or(vk::API_VERSION_1_0);
        let api_version = loader_version.min(vk::API_VERSION_1_3);
        let engine_name = CStr::from_bytes_with_nul(b"rust-model-inference\0").unwrap();
        let app_info = vk::ApplicationInfo {
            s_type: vk::StructureType::APPLICATION_INFO,
            p_next: std::ptr::null(),
            p_application_name: std::ptr::null(),
            application_version: 0,
            p_engine_name: engine_name.as_ptr(),
            engine_version: vk::make_api_version(0, 1, 0, 0),
            api_version,
        };

        let available_extensions = entry
            .enumerate_instance_extension_properties(None)
            .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
        let portability_name = vk::KhrPortabilityEnumerationFn::name();
        let portability_available = extension_available(&available_extensions, portability_name);
        let properties2_name = vk::KhrGetPhysicalDeviceProperties2Fn::name();
        let properties2_extension = api_version < vk::API_VERSION_1_1
            && extension_available(&available_extensions, properties2_name);
        let mut extension_names = Vec::with_capacity(2);
        if portability_available {
            extension_names.push(portability_name.as_ptr());
        }
        if properties2_extension {
            extension_names.push(properties2_name.as_ptr());
        }
        // The validation layer reports the exact hazard when a submission
        // reads memory a host write has not reached yet, so it is worth
        // turning on while looking for one.
        let validation_layer = CStr::from_bytes_with_nul(b"VK_LAYER_KHRONOS_validation\0").unwrap();
        let validation_requested = std::env::var_os("RMI_VULKAN_VALIDATION").is_some();
        // `c_char` is `i8` on x86_64 but `u8` on aarch64, so spell it out
        // instead of hardcoding `i8` or this fails to build on ARM.
        let layer_names: Vec<*const std::ffi::c_char> = if validation_requested {
            vec![validation_layer.as_ptr()]
        } else {
            Vec::new()
        };
        // Without a messenger the layer stays quiet, and synchronization
        // validation (the check that actually catches a read-before-write
        // hazard) is off by default, so ask for both.
        let debug_utils_name = vk::ExtDebugUtilsFn::name();
        let debug_utils_available =
            extension_available(&available_extensions, debug_utils_name) && validation_requested;
        if debug_utils_available {
            extension_names.push(debug_utils_name.as_ptr());
        }
        // Both arrays must outlive create_instance, which reads their pointers.
        let features = [
            vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION,
            vk::ValidationFeatureEnableEXT::BEST_PRACTICES,
        ];
        // ash 0.37 does not name this one, but the spec gives it the value 8.
        let disabled = [vk::ValidationFeatureDisableEXT::from_raw(8)];
        let validation_features = if debug_utils_available {
            // Keep GPU-assisted validation off; CPU-side checks suffice here.
            Some(vk::ValidationFeaturesEXT {
                s_type: vk::StructureType::VALIDATION_FEATURES_EXT,
                p_next: std::ptr::null(),
                enabled_validation_feature_count: features.len() as u32,
                p_enabled_validation_features: features.as_ptr(),
                disabled_validation_feature_count: disabled.len() as u32,
                p_disabled_validation_features: disabled.as_ptr(),
            })
        } else {
            None
        };
        let mut create_info = vk::InstanceCreateInfo {
            s_type: vk::StructureType::INSTANCE_CREATE_INFO,
            p_next: std::ptr::null(),
            p_application_info: &app_info,
            flags: if portability_available {
                vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
            } else {
                vk::InstanceCreateFlags::empty()
            },
            enabled_layer_count: layer_names.len() as u32,
            pp_enabled_layer_names: layer_names.as_ptr(),
            enabled_extension_count: extension_names.len() as u32,
            pp_enabled_extension_names: extension_names.as_ptr(),
        };
        if let Some(features) = validation_features.as_ref() {
            create_info.p_next = features as *const _ as *const std::ffi::c_void;
        }

        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?
        };
        let mut debug_messenger = None;
        if debug_utils_available {
            let debug_utils = ash::extensions::ext::DebugUtils::new(&entry, &instance);
            let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT {
                s_type: vk::StructureType::DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
                p_next: std::ptr::null(),
                flags: vk::DebugUtilsMessengerCreateFlagsEXT::empty(),
                message_severity: vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                message_type: vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                pfn_user_callback: Some(validation_log),
                p_user_data: std::ptr::null_mut(),
            };
            let messenger =
                unsafe { debug_utils.create_debug_utils_messenger(&messenger_info, None) };
            if let Ok(handle) = messenger {
                // The messenger has to outlive the instance, so it is owned by
                // the context and dropped with it.
                debug_messenger = Some((debug_utils, handle));
            }
        }
        Ok((
            instance,
            api_version,
            properties2_extension,
            debug_messenger,
        ))
    }

    fn device_candidates(
        entry: &ash::Entry,
        instance: &ash::Instance,
        instance_api_version: u32,
        properties2_extension: bool,
        diagnostics: bool,
    ) -> Result<Vec<DeviceCandidate>, VulkanError> {
        unsafe {
            let devices = instance
                .enumerate_physical_devices()
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
            let mut candidates = Vec::with_capacity(devices.len());
            for device in devices {
                let props = instance.get_physical_device_properties(device);
                let name = CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let families = instance.get_physical_device_queue_family_properties(device);
                let queue_family = families.iter().enumerate().find_map(|(index, family)| {
                    family
                        .queue_flags
                        .contains(vk::QueueFlags::COMPUTE)
                        .then_some(index as u32)
                });
                let Some(queue_family) = queue_family else {
                    continue;
                };

                let extensions = instance
                    .enumerate_device_extension_properties(device)
                    .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                let portability_subset =
                    extension_available(&extensions, vk::KhrPortabilitySubsetFn::name());
                let integer_dot_extension =
                    extension_available(&extensions, vk::KhrShaderIntegerDotProductFn::name());
                let float16_extension =
                    extension_available(&extensions, vk::KhrShaderFloat16Int8Fn::name());
                let external_memory_fd =
                    extension_available(&extensions, vk::KhrExternalMemoryFdFn::name());
                let api_version = props.api_version.min(instance_api_version);
                let can_use_integer_dot =
                    api_version >= vk::API_VERSION_1_3 || integer_dot_extension;
                let can_use_float16 = api_version >= vk::API_VERSION_1_2 || float16_extension;
                let can_query_features2 =
                    instance_api_version >= vk::API_VERSION_1_1 || properties2_extension;
                let integer_dot_product = can_use_integer_dot
                    && can_query_features2
                    && Self::integer_dot_product_supported(
                        entry,
                        instance,
                        device,
                        instance_api_version,
                    );
                let shader_float16 = can_use_float16
                    && can_query_features2
                    && Self::shader_float16_supported(
                        entry,
                        instance,
                        device,
                        instance_api_version,
                    );
                // The cooperative matrix extension is never promoted to core,
                // so the name has to be on the device and the feature has to
                // be supported before the shaders may use it.
                let cooperative_matrix = can_query_features2
                    && extension_available(&extensions, cooperative::EXTENSION_NAME)
                    && Self::cooperative_matrix_supported(
                        entry,
                        instance,
                        device,
                        instance_api_version,
                    );
                // The cooperative matrix extension needs the Vulkan memory
                // model: its shaders declare `OpMemoryModel Logical Vulkan`,
                // and the device scope of that model is a separate feature.
                let (vulkan_memory_model, vulkan_memory_model_device_scope) =
                    Self::vulkan_memory_model_supported(
                        entry,
                        instance,
                        device,
                        instance_api_version,
                        api_version,
                    );

                candidates.push(DeviceCandidate {
                    diagnostics,
                    queue_counts: families
                        .iter()
                        .enumerate()
                        .map(|(index, family)| (index as u32, family.queue_count))
                        .collect(),
                    physical_device: device,
                    queue_family,
                    name,
                    device_type: props.device_type,
                    api_version,
                    limits: props.limits,
                    portability_subset,
                    integer_dot_product,
                    shader_float16,
                    cooperative_matrix,
                    vulkan_memory_model,
                    vulkan_memory_model_device_scope,
                    shader_float64: instance.get_physical_device_features(device).shader_float64
                        != 0,
                    external_memory_fd,
                    // Activate host imports only on the integrated Apple
                    // configuration where file-backed buffers are tested.
                    external_memory_host: cfg!(target_os = "macos")
                        && props.vendor_id == 0x106b
                        && props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
                        && api_version >= vk::API_VERSION_1_1
                        && extension_available(&extensions, vk::ExtExternalMemoryHostFn::name()),
                });
            }
            Ok(candidates)
        }
    }

    unsafe fn integer_dot_product_supported(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        instance_api_version: u32,
    ) -> bool {
        let mut integer_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::builder()
            .push_next(&mut integer_dot)
            .build();
        if instance_api_version >= vk::API_VERSION_1_1 {
            instance.get_physical_device_features2(physical_device, &mut features);
        } else {
            ash::extensions::khr::GetPhysicalDeviceProperties2::new(entry, instance)
                .get_physical_device_features2(physical_device, &mut features);
        }
        integer_dot.shader_integer_dot_product == vk::TRUE
    }

    unsafe fn shader_float16_supported(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        instance_api_version: u32,
    ) -> bool {
        let mut float16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::builder()
            .push_next(&mut float16)
            .build();
        if instance_api_version >= vk::API_VERSION_1_1 {
            instance.get_physical_device_features2(physical_device, &mut features);
        } else {
            ash::extensions::khr::GetPhysicalDeviceProperties2::new(entry, instance)
                .get_physical_device_features2(physical_device, &mut features);
        }
        float16.shader_float16 == vk::TRUE
    }

    /// Whether the device can run cooperative matrix instructions.
    unsafe fn cooperative_matrix_supported(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        instance_api_version: u32,
    ) -> bool {
        let mut cooperative = cooperative::Features::new();
        let mut features = vk::PhysicalDeviceFeatures2::builder()
            .push_next(&mut cooperative)
            .build();
        if instance_api_version >= vk::API_VERSION_1_1 {
            instance.get_physical_device_features2(physical_device, &mut features);
        } else {
            ash::extensions::khr::GetPhysicalDeviceProperties2::new(entry, instance)
                .get_physical_device_features2(physical_device, &mut features);
        }
        cooperative.cooperative_matrix == vk::TRUE
    }

    /// Whether the device can run shaders in the Vulkan memory model, and
    /// whether it can give that model the device scope.
    ///
    /// The two features live in different structures depending on the
    /// version: the 1.2 structure carries them, and before that the
    /// extension's own structure does.
    unsafe fn vulkan_memory_model_supported(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        instance_api_version: u32,
        api_version: u32,
    ) -> (bool, bool) {
        if api_version >= vk::API_VERSION_1_2 {
            let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::builder()
                .push_next(&mut features12)
                .build();
            if instance_api_version >= vk::API_VERSION_1_1 {
                instance.get_physical_device_features2(physical_device, &mut features);
            } else {
                ash::extensions::khr::GetPhysicalDeviceProperties2::new(entry, instance)
                    .get_physical_device_features2(physical_device, &mut features);
            }
            return (
                features12.vulkan_memory_model == vk::TRUE,
                features12.vulkan_memory_model_device_scope == vk::TRUE,
            );
        }
        let mut model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::builder()
            .push_next(&mut model)
            .build();
        if instance_api_version >= vk::API_VERSION_1_1 {
            instance.get_physical_device_features2(physical_device, &mut features);
        } else {
            ash::extensions::khr::GetPhysicalDeviceProperties2::new(entry, instance)
                .get_physical_device_features2(physical_device, &mut features);
        }
        (
            model.vulkan_memory_model == vk::TRUE,
            model.vulkan_memory_model_device_scope == vk::TRUE,
        )
    }

    unsafe fn create_candidate_resources(
        instance: &ash::Instance,
        candidate: &DeviceCandidate,
    ) -> Result<DeviceResources, VulkanError> {
        let device = Self::create_device(instance, candidate)?;
        let queue = device.get_device_queue(candidate.queue_family, 0);
        // The keep-alive wants a queue of its own. The device has to
        // have one to spare.
        let keepalive_queue = match candidate.queue_counts.get(candidate.queue_family as usize) {
            Some(&(_, count)) if count > 1 => device.get_device_queue(candidate.queue_family, 1),
            _ => queue,
        };
        let (pipeline_layout, descriptor_set_layout, descriptor_pool, descriptor_set) =
            match Self::create_compute_pipeline(&device) {
                Ok(resources) => resources,
                Err(error) => {
                    device.destroy_device(None);
                    return Err(error);
                }
            };

        let pipeline = match candidate.pipeline_variant() {
            PipelineVariant::IntegerDotProduct => {
                match Self::create_pipeline_for_device(&device, pipeline_layout, SHADER_DP4A) {
                    Ok(pipeline) => pipeline,
                    Err(error) => {
                        eprintln!(
                            "[GPU] {} integer-dot-product pipeline unavailable: {error}; using baseline",
                            candidate.name
                        );
                        match Self::create_pipeline_for_device(&device, pipeline_layout, SHADER) {
                            Ok(pipeline) => pipeline,
                            Err(baseline_error) => {
                                Self::destroy_compute_resources(
                                    &device,
                                    pipeline_layout,
                                    descriptor_set_layout,
                                    descriptor_pool,
                                );
                                device.destroy_device(None);
                                return Err(baseline_error);
                            }
                        }
                    }
                }
            }
            PipelineVariant::Baseline => {
                match Self::create_pipeline_for_device(&device, pipeline_layout, SHADER) {
                    Ok(pipeline) => pipeline,
                    Err(error) => {
                        Self::destroy_compute_resources(
                            &device,
                            pipeline_layout,
                            descriptor_set_layout,
                            descriptor_pool,
                        );
                        device.destroy_device(None);
                        return Err(error);
                    }
                }
            }
        };

        let (command_pool, command_buffer, fence) =
            match Self::create_command_pool(&device, candidate.queue_family) {
                Ok(resources) => resources,
                Err(error) => {
                    device.destroy_pipeline(pipeline, None);
                    Self::destroy_compute_resources(
                        &device,
                        pipeline_layout,
                        descriptor_set_layout,
                        descriptor_pool,
                    );
                    device.destroy_device(None);
                    return Err(error);
                }
            };

        Ok(DeviceResources {
            device,
            queue,
            pipeline,
            pipeline_layout,
            descriptor_set_layout,
            descriptor_pool,
            descriptor_set,
            command_pool,
            command_buffer,
            fence,
            keepalive_queue,
        })
    }

    fn create_device(
        instance: &ash::Instance,
        candidate: &DeviceCandidate,
    ) -> Result<ash::Device, VulkanError> {
        // Two queues of the family: one for the real work, one for the
        // keep-alive that keeps the device busy while the host computes.
        let queue_count = match candidate.queue_counts.get(candidate.queue_family as usize) {
            Some(&(_, count)) if count > 1 => 2,
            _ => 1,
        };
        let queue_priorities = [1.0f32; 2];
        let queue_info = vk::DeviceQueueCreateInfo {
            s_type: vk::StructureType::DEVICE_QUEUE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: Default::default(),
            queue_family_index: candidate.queue_family,
            queue_count,
            p_queue_priorities: queue_priorities.as_ptr(),
        };

        let features = vk::PhysicalDeviceFeatures {
            shader_float64: candidate.shader_float64.into(),
            ..Default::default()
        };
        let mut integer_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures {
            shader_integer_dot_product: candidate.integer_dot_product.into(),
            ..Default::default()
        };
        let mut float16 = vk::PhysicalDeviceShaderFloat16Int8Features {
            shader_float16: candidate.shader_float16.into(),
            ..Default::default()
        };
        let mut memory_model = vk::PhysicalDeviceVulkanMemoryModelFeatures {
            vulkan_memory_model: candidate.vulkan_memory_model.into(),
            vulkan_memory_model_device_scope: candidate.vulkan_memory_model_device_scope.into(),
            ..Default::default()
        };
        // The cooperative matrix feature lives in the extension's own
        // structure, so it goes into the chain whatever the version is.
        let mut cooperative = cooperative::Features::new();
        cooperative.cooperative_matrix = candidate.cooperative_matrix.into();
        let mut next: *mut std::os::raw::c_void = std::ptr::null_mut();
        if candidate.integer_dot_product {
            next = &mut integer_dot as *mut _ as *mut std::os::raw::c_void;
        }
        if candidate.cooperative_matrix && candidate.diagnostics {
            cooperative.p_next = next;
            next = &mut cooperative as *mut _ as *mut std::os::raw::c_void;
        }
        // The 1.2 structure carries the 16-bit float and the memory model,
        // and it must be the only one of the three in the chain: the
        // specification forbids naming the same feature in two structures.
        //
        // It lives out here, not inside the branch below, because the
        // chain holds its address until `vkCreateDevice` runs: a structure
        // that dies at the end of its block leaves the driver reading a
        // stack slot that is already free, and that is a crash inside the
        // loader, not an error the driver reports.
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        features12.shader_float16 = candidate.shader_float16.into();
        // The memory model changes how the driver compiles every shader, so
        // only the diagnostic device turns it on.
        features12.vulkan_memory_model =
            (candidate.vulkan_memory_model && candidate.diagnostics).into();
        features12.vulkan_memory_model_device_scope =
            (candidate.vulkan_memory_model_device_scope && candidate.diagnostics).into();
        if candidate.api_version >= vk::API_VERSION_1_2 {
            features12.p_next = next;
            next = &mut features12 as *mut _ as *mut std::os::raw::c_void;
        } else {
            if candidate.shader_float16 {
                float16.p_next = next;
                next = &mut float16 as *mut _ as *mut std::os::raw::c_void;
            }
            if candidate.vulkan_memory_model && candidate.diagnostics {
                memory_model.p_next = next;
                next = &mut memory_model as *mut _ as *mut std::os::raw::c_void;
            }
        }
        let mut extension_names = Vec::with_capacity(6);
        if candidate.portability_subset {
            extension_names.push(vk::KhrPortabilitySubsetFn::name().as_ptr());
        }
        if candidate.external_memory_fd {
            extension_names.push(vk::KhrExternalMemoryFdFn::name().as_ptr());
        }
        if candidate.external_memory_host {
            extension_names.push(vk::ExtExternalMemoryHostFn::name().as_ptr());
        }
        // `VK_KHR_shader_integer_dot_product` is never promoted to core in any
        // Vulkan version, so the extension name must be requested whenever the
        // feature is. Gating it on the API version left the feature silently
        // ignored: the pipeline still built, but `OpSDot` returned zeros.
        if candidate.integer_dot_product {
            extension_names.push(vk::KhrShaderIntegerDotProductFn::name().as_ptr());
        }
        if candidate.shader_float16 && candidate.api_version < vk::API_VERSION_1_2 {
            extension_names.push(vk::KhrShaderFloat16Int8Fn::name().as_ptr());
        }
        // The cooperative matrix extension is never promoted to core either.
        // It belongs to the diagnostic device: the models' device does not
        // use the instructions, and enabling the extension there would
        // change the device for no reason.
        if candidate.cooperative_matrix && candidate.diagnostics {
            extension_names.push(cooperative::EXTENSION_NAME.as_ptr());
        }
        // Before 1.2 the memory model is an extension of its own.
        if candidate.vulkan_memory_model
            && candidate.diagnostics
            && candidate.api_version < vk::API_VERSION_1_2
        {
            extension_names.push(vk::KhrVulkanMemoryModelFn::name().as_ptr());
        }

        let device_info = vk::DeviceCreateInfo {
            s_type: vk::StructureType::DEVICE_CREATE_INFO,
            p_next: next.cast_const(),
            flags: Default::default(),
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: extension_names.len() as u32,
            pp_enabled_extension_names: extension_names.as_ptr(),
            p_enabled_features: &features,
            ..Default::default()
        };

        unsafe {
            instance
                .create_device(candidate.physical_device, &device_info, None)
                .map_err(|error| VulkanError::InitFailed(error.to_string()))
        }
    }

    fn create_compute_pipeline(
        device: &ash::Device,
    ) -> Result<
        (
            vk::PipelineLayout,
            vk::DescriptorSetLayout,
            vk::DescriptorPool,
            vk::DescriptorSet,
        ),
        VulkanError,
    > {
        let binding_descs = [
            storage_binding(0),
            storage_binding(1),
            storage_binding(2),
            storage_binding(3),
        ];

        let layout_info = vk::DescriptorSetLayoutCreateInfo {
            s_type: vk::StructureType::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: Default::default(),
            binding_count: 4,
            p_bindings: binding_descs.as_ptr(),
        };

        let descriptor_set_layout = unsafe {
            device
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| VulkanError::InitFailed(e.to_string()))?
        };

        let push_constant_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 128,
        };

        let pipeline_layout = unsafe {
            match device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo {
                    s_type: vk::StructureType::PIPELINE_LAYOUT_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: Default::default(),
                    set_layout_count: 1,
                    p_set_layouts: &descriptor_set_layout,
                    push_constant_range_count: 1,
                    p_push_constant_ranges: &push_constant_range,
                },
                None,
            ) {
                Ok(layout) => layout,
                Err(error) => {
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                    return Err(VulkanError::InitFailed(error.to_string()));
                }
            }
        };

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 4,
        }];

        let descriptor_pool = unsafe {
            match device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo {
                    s_type: vk::StructureType::DESCRIPTOR_POOL_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: Default::default(),
                    max_sets: 1,
                    pool_size_count: 1,
                    p_pool_sizes: pool_sizes.as_ptr(),
                },
                None,
            ) {
                Ok(pool) => pool,
                Err(error) => {
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                    return Err(VulkanError::InitFailed(error.to_string()));
                }
            }
        };

        let descriptor_set = unsafe {
            let alloc_info = vk::DescriptorSetAllocateInfo {
                s_type: vk::StructureType::DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                descriptor_pool,
                descriptor_set_count: 1,
                p_set_layouts: &descriptor_set_layout,
            };
            match device.allocate_descriptor_sets(&alloc_info) {
                Ok(sets) => sets[0],
                Err(error) => {
                    Self::destroy_compute_resources(
                        device,
                        pipeline_layout,
                        descriptor_set_layout,
                        descriptor_pool,
                    );
                    return Err(VulkanError::InitFailed(error.to_string()));
                }
            }
        };

        Ok((
            pipeline_layout,
            descriptor_set_layout,
            descriptor_pool,
            descriptor_set,
        ))
    }

    unsafe fn destroy_compute_resources(
        device: &ash::Device,
        pipeline_layout: vk::PipelineLayout,
        descriptor_set_layout: vk::DescriptorSetLayout,
        descriptor_pool: vk::DescriptorPool,
    ) {
        device.destroy_descriptor_pool(descriptor_pool, None);
        device.destroy_pipeline_layout(pipeline_layout, None);
        device.destroy_descriptor_set_layout(descriptor_set_layout, None);
    }

    fn create_pipeline_for_device(
        device: &ash::Device,
        pipeline_layout: vk::PipelineLayout,
        shader: &[u8],
    ) -> Result<vk::Pipeline, VulkanError> {
        // include_bytes! only guarantees byte alignment; Vulkan requires u32 words.
        let words = ash::util::read_spv(&mut std::io::Cursor::new(shader))
            .map_err(|error| VulkanError::ShaderCompileFailed(error.to_string()))?;
        let shader_module = unsafe {
            device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo {
                        s_type: vk::StructureType::SHADER_MODULE_CREATE_INFO,
                        p_next: std::ptr::null(),
                        flags: Default::default(),
                        code_size: shader.len(),
                        p_code: words.as_ptr(),
                    },
                    None,
                )
                .map_err(|e| VulkanError::ShaderCompileFailed(e.to_string()))?
        };

        // Keep scalar Qwen math consistent with this host's libm before Q8 rounding.
        let host_glibc = u32::from(cfg!(all(target_arch = "x86_64", target_env = "gnu")));
        let entries = [vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: 4,
        }];
        let specialization = vk::SpecializationInfo::builder()
            .map_entries(&entries)
            .data(bytemuck::bytes_of(&host_glibc));
        let stage = vk::PipelineShaderStageCreateInfo {
            s_type: vk::StructureType::PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: Default::default(),
            stage: vk::ShaderStageFlags::COMPUTE,
            module: shader_module,
            p_name: CStr::from_bytes_with_nul(b"main\0").unwrap().as_ptr(),
            p_specialization_info: &*specialization,
        };

        let pipeline = unsafe {
            let create_info = vk::ComputePipelineCreateInfo {
                s_type: vk::StructureType::COMPUTE_PIPELINE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: if std::env::var_os("RMI_VK_NO_OPT").is_some() {
                    vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
                } else {
                    vk::PipelineCreateFlags::empty()
                },
                stage,
                layout: pipeline_layout,
                base_pipeline_handle: vk::Pipeline::null(),
                base_pipeline_index: 0,
            };
            let result = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[create_info], None)
                .map(|pipelines| pipelines[0])
                .map_err(|(_, error)| VulkanError::ShaderCompileFailed(error.to_string()));
            device.destroy_shader_module(shader_module, None);
            result
        };
        pipeline
    }

    fn create_command_pool(
        device: &ash::Device,
        queue_family: u32,
    ) -> Result<(vk::CommandPool, vk::CommandBuffer, vk::Fence), VulkanError> {
        unsafe {
            let command_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo {
                        s_type: vk::StructureType::COMMAND_POOL_CREATE_INFO,
                        p_next: std::ptr::null(),
                        flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                        queue_family_index: queue_family,
                    },
                    None,
                )
                .map_err(|e| VulkanError::InitFailed(e.to_string()))?;

            let command_buffer =
                match device.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                    s_type: vk::StructureType::COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: std::ptr::null(),
                    command_pool,
                    level: vk::CommandBufferLevel::PRIMARY,
                    command_buffer_count: 1,
                }) {
                    Ok(command_buffers) => command_buffers[0],
                    Err(error) => {
                        device.destroy_command_pool(command_pool, None);
                        return Err(VulkanError::InitFailed(error.to_string()));
                    }
                };

            let fence = match device.create_fence(
                &vk::FenceCreateInfo {
                    s_type: vk::StructureType::FENCE_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: Default::default(),
                },
                None,
            ) {
                Ok(fence) => fence,
                Err(error) => {
                    device.destroy_command_pool(command_pool, None);
                    return Err(VulkanError::InitFailed(error.to_string()));
                }
            };

            Ok((command_pool, command_buffer, fence))
        }
    }

    unsafe fn update_descriptor_sets(
        &self,
        weight_buffer: vk::Buffer,
        input_buffer: vk::Buffer,
        scale_buffer: vk::Buffer,
        output_buffer: vk::Buffer,
    ) -> Result<(), VulkanError> {
        let make_info = |buffer: vk::Buffer| vk::DescriptorBufferInfo {
            buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        };
        let weight_info = make_info(weight_buffer);
        let input_info = make_info(input_buffer);
        let scale_info = make_info(scale_buffer);
        let output_info = make_info(output_buffer);

        let mk_write = |binding: u32, info: &vk::DescriptorBufferInfo| vk::WriteDescriptorSet {
            s_type: vk::StructureType::WRITE_DESCRIPTOR_SET,
            p_next: std::ptr::null(),
            dst_set: self.descriptor_set,
            dst_binding: binding,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            p_image_info: std::ptr::null(),
            p_buffer_info: info,
            p_texel_buffer_view: std::ptr::null(),
        };

        let desc_writes = [
            mk_write(0, &weight_info),
            mk_write(1, &input_info),
            mk_write(2, &scale_info),
            mk_write(3, &output_info),
        ];

        self.device.update_descriptor_sets(&desc_writes, &[]);

        Ok(())
    }

    fn find_memory_type(
        &self,
        type_filter: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        unsafe {
            let mem_props = self
                .instance
                .get_physical_device_memory_properties(self._physical_device);
            for i in 0..mem_props.memory_type_count {
                if (type_filter & (1 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(properties)
                {
                    return Some(i);
                }
            }
            None
        }
    }
}

// SAFETY: mapped device memory is host-addressable process-wide; all use of
// the mapped pointers is serialized by `VulkanContext::mutex`.
#[cfg(feature = "vulkan")]
unsafe impl Send for GpuBuffer {}
#[cfg(feature = "vulkan")]
unsafe impl Sync for GpuBuffer {}

#[cfg(feature = "vulkan")]
impl Clone for GpuBuffer {
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(feature = "vulkan")]
impl Copy for GpuBuffer {}

#[cfg(feature = "vulkan")]
impl VulkanContext {
    /// Drain a submission that a failure-injection test left uncertain, so the
    /// next test starts from a known-idle command buffer. Test-only: a real
    /// run must never pretend the device is healthy after an uncertain submit.
    #[cfg(test)]
    pub(crate) fn reset_uncertain_for_test(&self) {
        if let Ok(mut submission) = self.mutex.lock() {
            if submission.uncertain {
                let _ = self.recover_commands(&mut submission);
                submission.uncertain = false;
            }
        }
    }

    pub(crate) fn shutdown(&self) -> Result<(), VulkanError> {
        let mut submission = self
            .mutex
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan command mutex poisoned".into()))?;
        if submission.shutdown {
            return Ok(());
        }
        // A fence covers submitted commands; final teardown also drains the device.
        submission.uncertain = true;
        self.recover_commands(&mut submission)?;
        let mut weights = self
            .weight_cache
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan weight cache poisoned".into()))?;
        let mut io = self
            .io_state
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan IO cache poisoned".into()))?;
        let mut pipelines = self
            .operator_pipelines
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan pipeline cache poisoned".into()))?;
        unsafe {
            for (_, buf) in weights.drain() {
                self.destroy_buffer(&buf);
            }
            let IoState {
                input_q8,
                scales,
                output,
            } = std::mem::take(&mut *io);
            for buf in [input_q8, scales, output].into_iter().flatten() {
                self.destroy_buffer(&buf);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            for pipeline in pipelines.take().into_iter().flatten() {
                self.device.destroy_pipeline(pipeline, None);
            }
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            if let Some(pool) = self.timestamp_pool {
                self.device.destroy_query_pool(pool, None);
            }
            self.device.destroy_device(None);
            if let Some((debug_utils, messenger)) = &self.debug_messenger {
                debug_utils.destroy_debug_utils_messenger(*messenger, None);
            }
            self.instance.destroy_instance(None);
        }
        submission.shutdown = true;
        Ok(())
    }
}

#[cfg(feature = "vulkan")]
impl Drop for VulkanContext {
    fn drop(&mut self) {
        if self.shutdown().is_ok() {
            unsafe { std::mem::ManuallyDrop::drop(&mut self.entry) };
        }
    }
}

/// Leak a dedicated `VulkanContext` for a test fixture, but remember the
/// pointer so the process-exit hook can tear the device down.
///
/// GPU fixtures need a `&'static VulkanContext` because the runtimes they
/// build borrow the context for the life of the test. A bare `Box::leak`
/// keeps the device and instance alive past the last test, so the driver's
/// worker threads are still running when its exit handlers unmap driver
/// code — which intermittently segfaults the test binary after the summary
/// (the crash lands in a `[vkrt]`/`[vkcf]`/`[vkps]` thread while the main
/// thread is inside the driver's `atexit` `dlclose`). Registering the leaked
/// pointer lets `shutdown_leaked_test_contexts` destroy each device before
/// the driver's own finalizers run.
#[cfg(all(test, feature = "vulkan"))]
pub(crate) fn leaked_test_context() -> &'static VulkanContext {
    let context = Box::leak(Box::new(
        VulkanContext::new().expect("Vulkan device required by this test"),
    ));
    register_leaked_context(context);
    context
}

#[cfg(all(test, feature = "vulkan"))]
static LEAKED_TEST_CONTEXTS: Mutex<Vec<&'static VulkanContext>> = Mutex::new(Vec::new());

#[cfg(all(test, feature = "vulkan"))]
static LEAKED_TEST_CONTEXT_EXIT_HOOK: OnceLock<()> = OnceLock::new();

#[cfg(all(test, feature = "vulkan"))]
fn register_leaked_context(context: &'static VulkanContext) {
    LEAKED_TEST_CONTEXT_EXIT_HOOK.get_or_init(|| {
        extern "C" {
            fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
        }
        // The driver registers its own exit callbacks while the instance
        // above was created, i.e. before this call, so LIFO ordering runs
        // our hook first and the devices are gone before its `dlclose`.
        if unsafe { atexit(shutdown_leaked_test_contexts) } != 0 {
            panic!("cannot register the Vulkan test-context exit hook");
        }
    });
    LEAKED_TEST_CONTEXTS
        .lock()
        .expect("Vulkan test-context registry poisoned")
        .push(context);
}

#[cfg(all(test, feature = "vulkan"))]
extern "C" fn shutdown_leaked_test_contexts() {
    if let Ok(contexts) = LEAKED_TEST_CONTEXTS.lock() {
        for context in contexts.iter() {
            // shutdown() destroys the device and instance but keeps the
            // loader entry mapped; the driver's finalizers still call it.
            let _ = context.shutdown();
        }
    }
}

#[cfg(feature = "vulkan")]
unsafe fn load_entry() -> Result<ash::Entry, VulkanError> {
    ash::Entry::load()
        .or_else(|error| {
            #[cfg(target_os = "macos")]
            for path in [
                "/opt/homebrew/lib/libvulkan.dylib",
                "/usr/local/lib/libvulkan.dylib",
            ] {
                if let Ok(entry) = ash::Entry::load_from(path) {
                    return Ok(entry);
                }
            }
            Err(error)
        })
        .map_err(|error| VulkanError::InitFailed(error.to_string()))
}

#[cfg(feature = "vulkan")]
fn rejection_reason(candidate: &DeviceCandidate) -> Option<String> {
    let limits = &candidate.limits;
    if limits.max_compute_work_group_invocations < 64 {
        return Some("maxComputeWorkGroupInvocations is below 64".into());
    }
    if limits.max_compute_work_group_size[0] < 64 {
        return Some("maxComputeWorkGroupSize[0] is below 64".into());
    }
    if limits.max_compute_shared_memory_size < Q8_SHARED_BYTES {
        return Some(format!(
            "maxComputeSharedMemorySize {} is below {Q8_SHARED_BYTES}",
            limits.max_compute_shared_memory_size
        ));
    }
    None
}

#[cfg(feature = "vulkan")]
fn rank_supported(mut candidates: Vec<DeviceCandidate>) -> Vec<DeviceCandidate> {
    candidates.retain(|candidate| rejection_reason(candidate).is_none());
    candidates.sort_by_key(|candidate| match candidate.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 3,
        _ => 4,
    });
    candidates
}

/// Pin the Vulkan device when the host has more than one.
///
/// The loader and the NVIDIA ICD both ignore `CUDA_VISIBLE_DEVICES`, and the
/// loader's own `VK_LOADER_DEVICE_SELECT` cannot tell two identical cards
/// apart, so a shared host has no way to keep a run off a busy GPU. The
/// selector is either an index into the ranked list or a substring of the
/// device name; an unknown selector keeps every candidate.
#[cfg(feature = "vulkan")]
fn select_device(candidates: Vec<DeviceCandidate>) -> Vec<DeviceCandidate> {
    let Ok(selector) = std::env::var("RMI_VK_DEVICE") else {
        return candidates;
    };
    let selector = selector.trim();
    if selector.is_empty() {
        return candidates;
    }
    let selected: Vec<DeviceCandidate> = match selector.parse::<usize>() {
        Ok(index) => candidates
            .get(index)
            .cloned()
            .map(|candidate| vec![candidate])
            .unwrap_or_default(),
        Err(_) => candidates
            .iter()
            .filter(|candidate| candidate.name.contains(selector))
            .cloned()
            .collect(),
    };
    if selected.is_empty() {
        eprintln!("[GPU] RMI_VK_DEVICE={selector} matched no Vulkan device");
        return candidates;
    }
    selected
}

#[cfg(feature = "vulkan")]
fn dispatch_grid(
    n_out: usize,
    limits: &vk::PhysicalDeviceLimits,
) -> Result<(u32, u32), VulkanError> {
    let max_x = limits.max_compute_work_group_count[0] as usize;
    let max_y = limits.max_compute_work_group_count[1] as usize;
    if n_out == 0 || max_x == 0 || max_y == 0 {
        return Err(VulkanError::UnsupportedShape(format!(
            "cannot dispatch {n_out} output rows"
        )));
    }
    let groups_x = n_out.min(max_x);
    let groups_y = n_out.div_ceil(groups_x);
    if groups_y > max_y {
        return Err(VulkanError::UnsupportedShape(format!(
            "{n_out} output rows exceed the device's 2D dispatch limit"
        )));
    }
    Ok((groups_x as u32, groups_y as u32))
}

#[cfg(feature = "vulkan")]
fn storage_binding(binding: u32) -> vk::DescriptorSetLayoutBinding {
    vk::DescriptorSetLayoutBinding {
        binding,
        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: 1,
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        p_immutable_samplers: std::ptr::null(),
    }
}

#[cfg(feature = "vulkan")]
/// The size above which an upload is worth splitting over threads.
const PARALLEL_UPLOAD_MINIMUM: usize = 1 << 20;
/// The threads a large upload is split over.
const PARALLEL_UPLOAD_THREADS: usize = 16;

fn extension_available(properties: &[vk::ExtensionProperties], name: &CStr) -> bool {
    properties
        .iter()
        .any(|property| unsafe { CStr::from_ptr(property.extension_name.as_ptr()) == name })
}

/// Classify a fence wait that did not succeed.
///
/// A **device loss** has a variant of its own: the device is gone, so every
/// later submission fails too — the caller must not treat it as a single
/// failed projection and carry on.
fn fence_wait_error(error: vk::Result) -> VulkanError {
    match error {
        vk::Result::TIMEOUT => VulkanError::Timeout,
        // Either side running out of memory is an allocation failure: it is
        // neither a timeout nor a device loss, and the caller can free
        // something and retry.
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
            VulkanError::OutOfMemory
        }
        vk::Result::ERROR_DEVICE_LOST => device_lost(),
        other => VulkanError::FenceWaitFailed(other),
    }
}

/// Classify a submission that the driver refused.
///
/// The submit can fail for the same reason the wait can: the device is gone.
/// That case gets the same variant, so the caller's handling of "the device
/// is gone" is the same wherever it is noticed.
fn submit_error(error: vk::Result) -> VulkanError {
    if error == vk::Result::ERROR_DEVICE_LOST {
        device_lost()
    } else {
        VulkanError::InitFailed(error.to_string())
    }
}

/// The device is gone.
///
/// A lost device is gone for the rest of the process: every later
/// submission fails the same way. So the error carries its own variant
/// **and** trips the process-wide breaker, which is what the `auto` policy
/// reads before it takes the device again — the fallback to the CPU happens
/// once, at the next session, instead of every projection failing on its
/// own.
#[cfg(feature = "vulkan")]
fn device_lost() -> VulkanError {
    mark_gpu_broken("the Vulkan device was lost");
    VulkanError::DeviceLost
}

#[cfg(not(feature = "vulkan"))]
fn device_lost() -> VulkanError {
    VulkanError::DeviceLost
}

#[derive(Debug)]
pub enum VulkanError {
    InitFailed(String),
    NoComputeDevice,
    ShaderCompileFailed(String),
    OutOfMemory,
    /// Shape the shader cannot execute (e.g. n_in beyond shared-memory
    /// capacity) — the caller should fall back to CPU for this matmul only.
    UnsupportedShape(String),
    FenceWaitFailed(vk::Result),
    /// The GPU did not complete the dispatch within the timeout.
    Timeout,
    /// The device is gone (a driver reset, a TDR, a lost device).
    ///
    /// It has its own variant because the disposition differs from a plain
    /// fence failure: the device stays gone, so the caller must not retry
    /// the projection and carry on. Taking the error trips the
    /// process-wide breaker, which is where the fallback to the CPU
    /// happens.
    DeviceLost,
}

impl VulkanError {
    /// Whether the device is gone: every later submission fails too.
    pub fn is_device_lost(&self) -> bool {
        matches!(self, VulkanError::DeviceLost)
            || matches!(
                self,
                VulkanError::FenceWaitFailed(vk::Result::ERROR_DEVICE_LOST)
            )
    }
}

impl std::fmt::Display for VulkanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VulkanError::InitFailed(s) => write!(f, "Vulkan init failed: {}", s),
            VulkanError::NoComputeDevice => write!(f, "No compute device found"),
            VulkanError::ShaderCompileFailed(s) => write!(f, "Shader compile failed: {}", s),
            VulkanError::OutOfMemory => write!(f, "Out of GPU memory"),
            VulkanError::UnsupportedShape(s) => write!(f, "Unsupported shape: {}", s),
            VulkanError::Timeout => write!(f, "GPU dispatch timed out"),
            VulkanError::FenceWaitFailed(error) => write!(f, "GPU fence wait failed ({error:?})"),
            VulkanError::DeviceLost => write!(f, "The Vulkan device was lost"),
        }
    }
}

/// The device errors carry their own message, so a caller that reports a
/// failure as a string does not have to spell the conversion out.
impl From<VulkanError> for String {
    fn from(error: VulkanError) -> Self {
        error.to_string()
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::{
        cooperative, dispatch_grid, gpu_broken, rank_supported, rejection_reason, DeviceCandidate,
        GpuBuffer, PipelineVariant, VulkanContext,
    };
    use ash::vk;
    use std::sync::atomic::Ordering;

    #[test]
    fn fence_wait_distinguishes_device_loss_from_timeout() {
        use super::{fence_wait_error, VulkanError};
        assert!(matches!(
            fence_wait_error(vk::Result::TIMEOUT),
            VulkanError::Timeout
        ));
        assert!(matches!(
            fence_wait_error(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            VulkanError::OutOfMemory
        ));
        // The host side running out of memory is an allocation failure too.
        assert!(matches!(
            fence_wait_error(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            VulkanError::OutOfMemory
        ));
        // The device-lost case trips the process-wide breaker, so it runs in
        // a child process: the breaker is process-wide and other tests read
        // it concurrently.
    }

    /// A lost device has its own variant, and taking it trips the
    /// process-wide breaker: the device stays gone, so the fallback to the
    /// CPU happens once (at the next session) instead of every projection
    /// failing on its own.
    ///
    /// The breaker is process-wide and other tests read it concurrently, so
    /// the part that trips it runs in a **child process** — the same
    /// pattern `prebroken_legacy_q8_uses_every_cpu_worker_partition` uses.
    /// The parent checks that the child agrees and that its own breaker is
    /// untouched.
    #[test]
    fn a_device_loss_has_its_own_variant_and_trips_the_breaker() {
        const CHILD: &str = "RMI_VULKAN_DEVICE_LOST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vulkan::tests::a_device_loss_has_its_own_variant_and_trips_the_breaker",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            // The child tripped its own breaker; this process must not have.
            assert!(
                !gpu_broken(),
                "the device-loss path must not disable the device in this process"
            );
            return;
        }

        use super::{fence_wait_error, submit_error, VulkanError};
        crate::vulkan::reset_gpu_broken_for_test();
        assert!(!super::gpu_broken());

        let error = fence_wait_error(vk::Result::ERROR_DEVICE_LOST);
        assert!(matches!(error, VulkanError::DeviceLost));
        assert!(error.is_device_lost());
        assert!(super::gpu_broken(), "the device path must be disabled");

        // The same classification on the submit path.
        crate::vulkan::reset_gpu_broken_for_test();
        let error = submit_error(vk::Result::ERROR_DEVICE_LOST);
        assert!(matches!(error, VulkanError::DeviceLost));
        assert!(super::gpu_broken());

        // The other failures are not device losses and leave the breaker
        // alone: a timeout or an allocation failure can be retried.
        crate::vulkan::reset_gpu_broken_for_test();
        assert!(!fence_wait_error(vk::Result::TIMEOUT).is_device_lost());
        assert!(!fence_wait_error(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY).is_device_lost());
        assert!(!submit_error(vk::Result::ERROR_INITIALIZATION_FAILED).is_device_lost());
        assert!(!super::gpu_broken());
    }

    #[test]
    fn mapped_ranges_align_subregions_and_clip_to_the_mapped_allocation() {
        let buffer = GpuBuffer {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 3700,
            allocation_bytes: 3712,
            mapped: std::ptr::null_mut(),
        };
        for (offset, size, expected) in [
            (3216, 132, (3200, 192)),
            (3360, 260, (3328, 320)),
            (3632, 68, (3584, 128)),
            (0, 64, (0, 64)),
        ] {
            let range = buffer.mapped_range(offset, size, 64).unwrap();
            assert_eq!((range.offset, range.size), expected);
        }
        let tail = buffer.mapped_range(3696, 4, 256).unwrap();
        assert_eq!((tail.offset, tail.size), (3584, 128));
        assert!(buffer.mapped_range(3696, 5, 64).is_err());
        assert!(buffer.mapped_range(u64::MAX, 2, 64).is_err());
        assert!(buffer.mapped_range(0, 0, 64).is_err());
        assert!(buffer.mapped_range(0, 1, 0).is_err());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn legacy_cached_weight_cleanup_waits_for_idle_and_invalidates_host_key() {
        let context = VulkanContext::new().unwrap();
        let mut weight = vec![1u8; 34];
        weight[..2].copy_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
        let key = (weight.as_ptr() as usize, weight.len());
        context.fail_fence_wait.store(true, Ordering::Relaxed);
        assert!(
            unsafe { context.matmul_q8_0(&weight, &[1; 32], &[1.0], &mut [0.0], 32, 1) }.is_err()
        );
        let live = context.compute_stats().live_allocation_bytes;
        context.fail_wait_idle.store(true, Ordering::Relaxed);
        context.release_cached_weight(&weight);
        assert_eq!(context.compute_stats().live_allocation_bytes, live);
        assert!(!context.weight_cache.lock().unwrap().contains_key(&key));
        assert!(context.mutex.lock().unwrap().uncertain);

        context.fail_wait_idle.store(false, Ordering::Relaxed);
        weight[2..].fill(2);
        let mut output = [0.0];
        unsafe {
            context
                .matmul_q8_0(&weight, &[1; 32], &[1.0], &mut output, 32, 1)
                .unwrap();
        }
        assert_eq!(output, [64.0]);
        assert!(!context.mutex.lock().unwrap().uncertain);
        assert_eq!(context.compute_stats().live_allocation_bytes, live);
        context.release_cached_weight(&weight);
        assert!(context.compute_stats().live_allocation_bytes < live);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn warmup_releases_temporary_cached_weights() {
        let context = VulkanContext::new().unwrap();
        context.warmup().unwrap();
        assert!(context.weight_cache.lock().unwrap().is_empty());
        let live = context.compute_stats().live_allocation_bytes;
        context.warmup().unwrap();
        assert!(context.weight_cache.lock().unwrap().is_empty());
        assert_eq!(context.compute_stats().live_allocation_bytes, live);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn vulkan_shutdown_drains_device_and_rejects_later_submissions() {
        let context = VulkanContext::new().unwrap();
        context.warmup().unwrap();
        context.operator_pipelines().unwrap();
        context.shutdown().unwrap();
        assert_eq!(context.compute_stats().live_allocation_bytes, 0);
        assert_eq!(context.idle_waits.load(Ordering::Relaxed), 1);
        assert!(context.warmup().is_err());
        context.shutdown().unwrap();
        assert_eq!(context.idle_waits.load(Ordering::Relaxed), 1);
        // Drop must not destroy the already-released Vulkan handles a second time.
        drop(context);
    }

    #[test]
    fn shader_module_receives_aligned_spirv_words() {
        unsafe extern "system" fn create_shader_module(
            _: vk::Device,
            info: *const vk::ShaderModuleCreateInfo,
            _: *const vk::AllocationCallbacks,
            _: *mut vk::ShaderModule,
        ) -> vk::Result {
            let info = &*info;
            if info.p_code.align_offset(std::mem::align_of::<u32>()) != 0 {
                return vk::Result::ERROR_UNKNOWN;
            }
            let bytes = std::slice::from_raw_parts(info.p_code.cast::<u8>(), info.code_size);
            if bytes != super::SHADER {
                return vk::Result::ERROR_INVALID_SHADER_NV;
            }
            // Stop at the driver boundary after checking alignment and every byte.
            vk::Result::ERROR_INITIALIZATION_FAILED
        }

        unsafe extern "system" fn get_device_proc_addr(
            _: vk::Device,
            name: *const std::ffi::c_char,
        ) -> vk::PFN_vkVoidFunction {
            if std::ffi::CStr::from_ptr(name).to_bytes() == b"vkCreateShaderModule" {
                Some(std::mem::transmute(
                    create_shader_module as vk::PFN_vkCreateShaderModule,
                ))
            } else {
                None
            }
        }

        let instance_fn = vk::InstanceFnV1_0::load(|name| {
            if name.to_bytes() == b"vkGetDeviceProcAddr" {
                get_device_proc_addr as *const () as *const std::ffi::c_void
            } else {
                std::ptr::null()
            }
        });
        let device = unsafe { ash::Device::load(&instance_fn, vk::Device::null()) };
        let mut storage = vec![0u8; super::SHADER.len() + 4];
        let offset = (5 - (storage.as_ptr() as usize % 4)) % 4;
        let shader = &mut storage[offset..offset + super::SHADER.len()];
        shader.copy_from_slice(super::SHADER);
        assert_eq!(shader.as_ptr() as usize % 4, 1);
        let error =
            VulkanContext::create_pipeline_for_device(&device, vk::PipelineLayout::null(), shader)
                .unwrap_err();
        assert!(
            matches!(error, super::VulkanError::ShaderCompileFailed(ref message)
            if message == &vk::Result::ERROR_INITIALIZATION_FAILED.to_string())
        );
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_context_drop_retains_uncertain_resources() {
        let context = VulkanContext::new().unwrap();
        context.fail_fence_wait.store(true, Ordering::Relaxed);
        assert!(super::ops::TokenCommands::begin(&context)
            .unwrap()
            .submit_and_wait()
            .is_err());
        let waits = context.idle_waits.clone();
        context.fail_wait_idle.store(true, Ordering::Relaxed);
        let device = context.device.clone();
        let instance = context.instance.clone();
        // Copies let this test reclaim resources intentionally retained by Drop.
        let mut entry = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*context.entry) });
        let handles = (
            context.fence,
            context.command_pool,
            context.pipeline,
            context.pipeline_layout,
            context.descriptor_set_layout,
            context.descriptor_pool,
        );
        drop(context);
        assert_eq!(waits.load(Ordering::Relaxed), 1);
        unsafe {
            device.device_wait_idle().unwrap();
            assert!(device.get_fence_status(handles.0).unwrap());
            device.destroy_fence(handles.0, None);
            device.destroy_command_pool(handles.1, None);
            device.destroy_pipeline(handles.2, None);
            device.destroy_pipeline_layout(handles.3, None);
            device.destroy_descriptor_set_layout(handles.4, None);
            device.destroy_descriptor_pool(handles.5, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
            std::mem::ManuallyDrop::drop(&mut entry);
        }
    }

    fn candidate_for_test(
        device_type: vk::PhysicalDeviceType,
        integer_dot_product: bool,
        shared_bytes: u32,
    ) -> DeviceCandidate {
        let mut limits = vk::PhysicalDeviceLimits::default();
        limits.max_compute_work_group_invocations = 64;
        limits.max_compute_work_group_size[0] = 64;
        limits.max_compute_work_group_count = [65_535, 65_535, 65_535];
        limits.max_compute_shared_memory_size = shared_bytes;
        DeviceCandidate {
            queue_counts: Vec::new(),
            physical_device: vk::PhysicalDevice::null(),
            queue_family: 0,
            name: match device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => "test-discrete",
                _ => "test-integrated",
            }
            .into(),
            device_type,
            api_version: vk::API_VERSION_1_1,
            limits,
            portability_subset: false,
            integer_dot_product,
            shader_float16: false,
            cooperative_matrix: false,
            diagnostics: false,
            vulkan_memory_model: false,
            vulkan_memory_model_device_scope: false,
            shader_float64: false,
            external_memory_fd: false,
            external_memory_host: false,
        }
    }

    #[test]
    fn device_summary_distinguishes_shader_float16_and_float64() {
        let mut device =
            candidate_for_test(vk::PhysicalDeviceType::INTEGRATED_GPU, true, 32 * 1024);
        device.shader_float16 = true;
        assert_eq!(
            device.feature_summary(),
            "int8 dot product: supported, shader f16: supported, shader f64: unavailable"
        );
    }

    #[test]
    fn baseline_accepts_compute_without_int64_or_dot_product() {
        let candidate =
            candidate_for_test(vk::PhysicalDeviceType::INTEGRATED_GPU, false, 32 * 1024);
        assert_eq!(rejection_reason(&candidate), None);
        assert_eq!(candidate.pipeline_variant(), PipelineVariant::Baseline);
    }

    #[test]
    fn unsupported_discrete_is_removed_before_ranking() {
        let bad = candidate_for_test(vk::PhysicalDeviceType::DISCRETE_GPU, true, 8 * 1024);
        let good = candidate_for_test(vk::PhysicalDeviceType::INTEGRATED_GPU, false, 32 * 1024);
        let names: Vec<_> = rank_supported(vec![bad, good])
            .into_iter()
            .map(|value| value.name)
            .collect();
        assert_eq!(names, ["test-integrated"]);
    }

    #[test]
    fn prebroken_legacy_q8_uses_every_cpu_worker_partition() {
        // The breaker is process-wide and other tests read it concurrently.
        const CHILD: &str = "RMI_VULKAN_PREBROKEN_Q8_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vulkan::tests::prebroken_legacy_q8_uses_every_cpu_worker_partition",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        assert!(!gpu_broken());
        crate::ops::mark_gpu_broken("test pre-broken legacy Q8 state");
        assert!(
            gpu_broken(),
            "Q8 dispatch must share the public GPU breaker"
        );

        let mut weight = Vec::new();
        for value in 1i8..=4 {
            weight.extend_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
            weight.extend(std::iter::repeat_n(value as u8, 32));
        }
        let input_q8 = [1u8; 32];
        let input_scales = [1.0f32];
        let mut output = [0.0f32; 4];
        for worker in 0..2 {
            crate::ops::matmul_q8_0_quantized_parallel_rows(
                &weight,
                &input_q8,
                &input_scales,
                &mut output,
                32,
                4,
                worker,
                2,
            );
        }
        assert_eq!(output, [32.0, 64.0, 96.0, 128.0]);
    }

    #[test]
    fn vocabulary_projection_uses_two_dimensional_dispatch() {
        let mut limits = vk::PhysicalDeviceLimits::default();
        limits.max_compute_work_group_count = [65_535, 65_535, 65_535];
        assert_eq!(dispatch_grid(151_936, &limits).unwrap(), (65_535, 3));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn initializes_with_homebrew_moltenvk() {
        use std::path::Path;

        if ![
            "/opt/homebrew/lib/libvulkan.dylib",
            "/usr/local/lib/libvulkan.dylib",
        ]
        .iter()
        .any(|path| Path::new(path).exists())
        {
            eprintln!("skipping: no Homebrew Vulkan loader installed");
            return;
        }

        let context = VulkanContext::new().expect("Homebrew MoltenVK should initialize");
        assert!(!context.device_name().is_empty());
    }

    /// What the device can actually do, so kernel work is aimed at real ceilings.
    ///
    /// The Q8_0 tiled matmul tops out around 4.0 TOP/s, which is already below the
    /// 5.9 TOP/s a PyTorch reference sustains, so no amount of Q8 tuning closes the
    /// gap. F16 tensor cores are the only route past it, and whether they are
    /// reachable at all is a property of the device, not of the shader: an 8-wide
    /// subgroup dot is what the hardware turns into a matrix instruction. This
    /// prints the subgroup geometry and the feature bits that decide it, so the
    /// next kernel is written against a measured bound rather than a hope.
    #[test]
    #[ignore = "prints device capabilities"]
    fn print_subgroup_and_f16_capabilities() {
        use std::ffi::c_void;
        crate::ops::float::enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let instance = &context.instance;
        let physical = context._physical_device;

        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default();
        properties.p_next = &mut subgroup as *mut _ as *mut c_void;
        unsafe { instance.get_physical_device_properties2(physical, &mut properties) };

        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default();
        features.p_next = &mut features12 as *mut _ as *mut c_void;
        unsafe { instance.get_physical_device_features2(physical, &mut features) };

        let ops = subgroup.supported_operations;
        let named = [
            (vk::SubgroupFeatureFlags::BASIC, "BASIC"),
            (vk::SubgroupFeatureFlags::VOTE, "VOTE"),
            (vk::SubgroupFeatureFlags::ARITHMETIC, "ARITHMETIC"),
            (vk::SubgroupFeatureFlags::BALLOT, "BALLOT"),
            (vk::SubgroupFeatureFlags::SHUFFLE, "SHUFFLE"),
            (
                vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
                "SHUFFLE_RELATIVE",
            ),
            (vk::SubgroupFeatureFlags::CLUSTERED, "CLUSTERED"),
            (vk::SubgroupFeatureFlags::QUAD, "QUAD"),
        ];
        eprintln!("device: {}", context.device_name);
        eprintln!("  subgroup_size: {}", subgroup.subgroup_size);
        eprintln!(
            "  shared_memory: {} bytes  workgroup_invocations: {}",
            properties.properties.limits.max_compute_shared_memory_size,
            properties
                .properties
                .limits
                .max_compute_work_group_invocations
        );
        eprintln!("  shaderFloat16: {}", features12.shader_float16 == vk::TRUE);
        let available: Vec<&str> = named
            .iter()
            .filter(|(flag, _)| ops.contains(*flag))
            .map(|(_, name)| *name)
            .collect();
        eprintln!("  subgroup ops: {}", available.join(", "));
        eprintln!(
            "  8-wide float dot usable: {}",
            ops.contains(vk::SubgroupFeatureFlags::ARITHMETIC) && subgroup.subgroup_size >= 8
        );
        // Core subgroup ops stop at ARITHMETIC: there is no DOT, so the portable route
        // to a matrix instruction is closed. Cooperative matrix is the only way left,
        // and the device does advertise it.
        //
        // It is still not reachable from here. The shader build is GLSL through
        // glslang, and glslang 16.0.0 does not implement GL_KHR_cooperative_matrix:
        // `layout(cooperative_matrix)` is an unrecognised layout qualifier and there
        // is no cooperative_matrix type, so a shader here cannot be written in it.
        // Getting there means hand-assembling OpCooperativeMatrixMulAddKHR with its
        // type and scope decorations, and teaching the build to accept SPIR-V that
        // no .comp produced.
        //
        // That is the ceiling for F16 on this machine. The Q8_0 kernel gets 4 to 8 MACs
        // per instruction from dotPacked4x8EXT while scalar FFMA gets one, so F16 is
        // instruction-bound rather than bandwidth-bound, and the wins left for it are
        // the ones that delete instructions -- native unpackHalf2x16, packed shared
        // staging -- not ones that add tensor cores.
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map(|list| {
                list.iter()
                    .map(|e| {
                        // ash hands back a fixed-size NUL-padded array, so the name
                        // has to be trimmed before it compares equal to anything.
                        let raw = &e.extension_name;
                        let end = raw.iter().position(|b| *b == 0).unwrap_or(raw.len());
                        let bytes: Vec<u8> = raw[..end].iter().map(|&byte| byte as u8).collect();
                        String::from_utf8_lossy(&bytes).into_owned()
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        for wanted in [
            "VK_NV_cooperative_matrix",
            "VK_KHR_cooperative_matrix",
            "VK_EXT_shader_subgroup_matrix_multiply",
            "VK_NV_shader_subgroup_partitioned",
        ] {
            eprintln!("  {wanted}: {}", extensions.iter().any(|n| n == wanted));
        }
        let matrix_ish: Vec<&String> = extensions
            .iter()
            .filter(|n| n.contains("matrix") || n.contains("tensor"))
            .collect();
        eprintln!("  matrix/tensor extensions: {matrix_ish:?}");
    }

    /// The shapes the device can multiply with a cooperative matrix.
    ///
    /// A cooperative matrix of a shape the device does not have cannot be
    /// emulated, so this list is the ceiling of the tensor core route: it
    /// says which matrix multiply a shader may issue at all.
    #[test]
    #[ignore = "prints device capabilities"]
    fn print_cooperative_matrix_shapes() {
        crate::ops::float::enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let physical = context._physical_device;
        let Some(query) =
            (unsafe { cooperative::load_shape_query(&context.entry, context.instance.handle()) })
        else {
            eprintln!("skipped: the loader does not know the cooperative matrix query");
            return;
        };
        let shapes = unsafe { cooperative::query_shapes(physical, query) };
        eprintln!("cooperative matrix shapes: {}", shapes.len());
        for shape in &shapes {
            eprintln!(
                "  {}x{}x{}  a={} b={} c={} result={} scope={} saturating={}",
                shape.m_size,
                shape.n_size,
                shape.k_size,
                cooperative::component_name(shape.a_type),
                cooperative::component_name(shape.b_type),
                cooperative::component_name(shape.c_type),
                cooperative::component_name(shape.result_type),
                cooperative::scope_name(shape.scope),
                shape.saturating_accumulation != 0,
            );
        }
    }
}
