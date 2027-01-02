//! Float conversions + GPU/CPU feature detection.

use std::sync::atomic::Ordering;

use std::sync::OnceLock;

#[cfg(any(target_arch = "x86_64", feature = "vulkan"))]
use std::sync::atomic::AtomicBool;

#[cfg(target_arch = "x86_64")]
static GPU_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(not(target_arch = "x86_64"))]
static GPU_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// The GPU request of the calling thread.
//
// libtest runs tests concurrently in one process, and the integration test
// binaries link the library without `cfg(test)`, so a process-wide flag set
// by one test changes the backend of every CPU-only test running next to it
// (bit-exact prefill comparisons then compare GPU numerics against CPU
// numerics), and the failing set changes with scheduling. The request lives
// in thread-local storage: the test thread asks for the device with
// `enable_gpu` (the unit tests) or `enable_gpu_for_this_thread` (the
// integration tests), and `ComputePool` copies the flag to its workers at
// dispatch time. The binary's own path stays process-wide.
thread_local! {
    static GPU_ENABLED_TLS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// How many thread-scoped requests this thread holds. A guard drops one
    /// at a time, so a nested request does not clear the flag early.
    static GPU_REQUEST_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Set once on a `ComputePool` worker. `enable_gpu` must never run there:
    /// the worker would hold `GPU_TEST_LOCK` until the pool drops.
    static COMPUTE_POOL_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn enable_gpu() {
    // libtest runs unit tests concurrently in one process, while the Vulkan
    // device and its command buffer/fence are process-wide singletons. Hold
    // the device for this test thread's lifetime so GPU tests cannot submit
    // through the same fence at the same time; the scope also clears
    // GPU_BROKEN/`uncertain` so one test's injected failure cannot steer the
    // next test onto the CPU path.
    #[cfg(all(test, feature = "vulkan"))]
    {
        // Both guards would otherwise deadlock the suite instead of failing:
        // the lock is held by the test thread's TLS scope, so a worker that
        // takes it would block every later GPU test.
        //
        // `assert!`, not `debug_assert!`: `cfg(test)` and `cfg(feature =
        // "vulkan")` do not depend on the build profile, so this guard is
        // compiled into every test+vulkan build -- including `release-fast`,
        // the profile the repository's real-weight recipes use. A
        // `debug_assert!` is compiled out there, and a deadlock in that
        // configuration would hang the run instead of failing it.
        assert!(
            !COMPUTE_POOL_WORKER.with(|worker| worker.get()),
            "enable_gpu() called on a ComputePool worker; it would hold the \
             GPU test lock until the pool drops"
        );
        assert!(
            rayon::current_thread_index().is_none(),
            "enable_gpu() called on a rayon worker; it would hold the GPU \
             test lock for the rayon pool's lifetime"
        );
        acquire_gpu_test_scope();
        set_thread_gpu_requested(true);
    }
    // Raw readers (the wgpu context, integration tests) still see a request.
    // Unit-test GPU policy reads `gpu_requested`, which is thread-scoped.
    GPU_ENABLED.store(true, Ordering::Relaxed);
}

/// A GPU request that belongs to one thread.
///
/// The request is visible to the thread that asked for it and to the
/// `ComputePool` workers it dispatches to, and to nobody else. Dropping the
/// guard ends the request, so the thread goes back to the CPU path.
#[cfg(not(test))]
#[must_use = "the request ends when the guard is dropped"]
pub struct GpuRequest {
    /// The device lock. The Vulkan device, its command buffer and its fence
    /// are process-wide singletons, so two GPU tests must not submit through
    /// the same fence at the same time.
    #[cfg(feature = "vulkan")]
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(not(test))]
impl Drop for GpuRequest {
    fn drop(&mut self) {
        GPU_REQUEST_DEPTH.with(|depth| {
            let remaining = depth.get().saturating_sub(1);
            depth.set(remaining);
            if remaining == 0 {
                GPU_ENABLED_TLS.with(|enabled| enabled.set(false));
            }
        });
    }
}

/// Ask for the device on the calling thread only.
///
/// The integration test binaries link the library without `cfg(test)`, so
/// `enable_gpu` leaves a process-wide request there: one GPU test in a
/// binary drags every CPU-only test of the same binary onto the device, and
/// the bit-exact comparisons then compare GPU numerics against CPU
/// numerics. This entry point keeps the request inside the calling thread
/// (and the `ComputePool` workers it dispatches to) and holds the device
/// lock, so the integration tests get the isolation the unit tests already
/// have.
///
/// The returned guard owns the request: hold it for as long as the test
/// wants the device.
#[cfg(not(test))]
pub fn enable_gpu_for_this_thread() -> GpuRequest {
    // The same guards the unit-test path has: a worker or a rayon thread
    // would hold the device lock until the pool drops.
    assert!(
        !COMPUTE_POOL_WORKER.with(|worker| worker.get()),
        "enable_gpu_for_this_thread() called on a ComputePool worker; it would \
         hold the GPU test lock until the pool drops"
    );
    assert!(
        rayon::current_thread_index().is_none(),
        "enable_gpu_for_this_thread() called on a rayon worker; it would hold \
         the GPU test lock for the rayon pool's lifetime"
    );
    #[cfg(feature = "vulkan")]
    let lock = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    GPU_REQUEST_DEPTH.with(|depth| depth.set(depth.get() + 1));
    GPU_ENABLED_TLS.with(|enabled| enabled.set(true));
    GpuRequest {
        #[cfg(feature = "vulkan")]
        _lock: lock,
    }
}

/// Mark a `ComputePool` worker so `enable_gpu` can reject a deadlocking call.
#[cfg(feature = "vulkan")]
pub(crate) fn mark_compute_pool_worker() {
    COMPUTE_POOL_WORKER.with(|worker| worker.set(true));
}

/// Refuse a GPU-policy query from a thread that cannot see the request.
///
/// The test-scoped GPU request lives in thread-local storage, and only the
/// test thread and the `ComputePool` workers inherit it. A rayon worker that
/// reads the policy would get `false` and silently take the CPU path, so a
/// device-parity test could pass without ever touching the device.
///
/// This is a `panic!` and not a `debug_assert!`: `cfg(test)` and
/// `cfg(feature = "vulkan")` do not depend on the build profile, so the guard
/// is compiled into every test+vulkan build. `debug-assertions` is off in
/// `release-fast` -- the profile the repository's real-weight recipes use --
/// and that is exactly the configuration where a silent CPU fallback would
/// hide a device path that never ran.
#[cfg(all(test, feature = "vulkan"))]
fn refuse_gpu_policy_from_rayon() {
    if rayon::current_thread_index().is_some() {
        panic!(
            "GPU policy queried from a rayon worker; GPU-capable work must run \
             on the test thread or ComputePool (see core/thread_pool.rs)"
        );
    }
}

pub fn gpu_requested() -> bool {
    #[cfg(all(test, feature = "vulkan"))]
    {
        // The GPU policy is inherited by ComputePool workers, not by rayon
        // workers. A query from rayon means the caller is about to make a
        // backend decision on a thread that cannot see the request, which
        // silently falls back to the CPU. Fail loudly in tests; production
        // keeps the process-wide flag.
        refuse_gpu_policy_from_rayon();
        GPU_ENABLED_TLS.with(|enabled| enabled.get())
    }
    #[cfg(not(test))]
    {
        // The binary asks for the device process-wide, an integration test
        // asks for it on its own thread. A thread that sees neither has no
        // device to use.
        if GPU_ENABLED.load(Ordering::Relaxed) {
            return true;
        }
        GPU_ENABLED_TLS.with(|enabled| enabled.get())
    }
    #[cfg(all(test, not(feature = "vulkan")))]
    {
        GPU_ENABLED.load(Ordering::Relaxed)
    }
}

/// Copy the dispatching thread's test-scoped GPU request into a pool worker.
#[cfg(feature = "vulkan")]
pub(crate) fn set_thread_gpu_requested(enabled: bool) {
    GPU_ENABLED_TLS.with(|flag| flag.set(enabled));
}

/// True when a GPU backend is active and healthy, i.e. matmul outputs are
/// produced by a fenced GPU dispatch owned by pool thread 0. Trunks use this
/// to route *element-wise post-matmul work* (silu, gating) to thread 0 over
/// the whole buffer instead of per-thread row slices — on the GPU path there
/// are no per-thread row owners, so per-thread post-op slices would read the
/// buffer before the dispatch completes.
#[cfg(feature = "vulkan")]
pub fn gpu_matmul_active() -> bool {
    !crate::core::thread_pool::gpu_matmul_disabled()
        && !crate::vulkan::gpu_broken()
        && get_vulkan_context()
            .map(|ctx| !ctx.is_software_icd())
            .unwrap_or(false)
}

#[cfg(not(feature = "vulkan"))]
pub fn gpu_matmul_active() -> bool {
    false
}

#[cfg(feature = "vulkan")]
pub fn gpu_broken() -> bool {
    crate::vulkan::gpu_broken()
}

#[cfg(feature = "vulkan")]
pub fn mark_gpu_broken(reason: &str) {
    crate::vulkan::mark_gpu_broken(reason);
}

#[cfg(feature = "vulkan")]
use crate::vulkan::VulkanContext;

#[cfg(feature = "wgpu")]
use crate::wgpu::WgpuContext;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use std::arch::asm;

#[cfg(target_arch = "x86_64")]
static HAS_AVX: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static HAS_AVX2_FMA: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static HAS_F16C: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static HAS_AVXVNNI: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static HAS_AVX512_FMA: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static HAS_AVX512_BW: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static HAS_AVX512_VNNI: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static INIT_DONE: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "vulkan")]
static VULKAN_CONTEXT: OnceLock<Result<VulkanContext, String>> = OnceLock::new();

/// Serializes unit tests that drive the shared Vulkan device.
///
/// `VULKAN_CONTEXT` is a singleton: the command buffer, fence, weight cache
/// and `uncertain` flag are shared by every test in the binary. libtest runs
/// tests concurrently, so without this lock two tests submitting through the
/// same fence see each other's failures and the set of failing tests changes
/// from run to run. [`enable_gpu`] takes the lock for the lifetime of the test
/// thread; [`gpu_test_guard`] lets a CPU-only test take the same lock when it
/// must not observe a concurrent GPU test's policy changes.
#[cfg(feature = "vulkan")]
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(all(test, feature = "vulkan"))]
thread_local! {
    /// Kept in thread-local storage so the lock is released when libtest's
    /// per-test thread exits, whether the test passed or panicked.
    static GPU_TEST_SCOPE: std::cell::RefCell<Option<GpuTestScope>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, feature = "vulkan"))]
pub(crate) struct GpuTestScope {
    /// `None` for the handle returned by [`gpu_test_guard`] when this thread
    /// already owns the lock (the TLS scope keeps it until thread exit).
    _lock: Option<std::sync::MutexGuard<'static, ()>>,
}

#[cfg(all(test, feature = "vulkan"))]
impl Drop for GpuTestScope {
    fn drop(&mut self) {
        // The thread-scoped request dies with the thread that asked for it.
        // Only the scope that holds the lock owns the request: the handle
        // `gpu_test_guard` returns borrows the same scope.
        if self._lock.is_some() {
            GPU_ENABLED_TLS.with(|enabled| enabled.set(false));
        }
        #[cfg(all(test, feature = "vulkan"))]
        reset_gpu_globals_for_test();
    }
}

#[cfg(all(test, feature = "vulkan"))]
fn acquire_gpu_test_scope() {
    GPU_TEST_SCOPE.with(|slot| {
        if slot.borrow().is_none() {
            let lock = GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            *slot.borrow_mut() = Some(GpuTestScope { _lock: Some(lock) });
        }
        // `--test-threads=1` reuses one thread, so the TLS scope never drops
        // between tests: clear whatever the previous test left behind.
        #[cfg(all(test, feature = "vulkan"))]
        reset_gpu_globals_for_test();
    });
}

/// Hold the device for a test that must run on the CPU path: no GPU test can
/// run concurrently, and the process policy starts (and ends) at CPU.
#[cfg(all(test, feature = "vulkan"))]
pub(crate) fn gpu_test_guard() -> GpuTestScope {
    acquire_gpu_test_scope();
    GpuTestScope { _lock: None }
}

#[cfg(all(test, feature = "vulkan"))]
fn reset_gpu_globals_for_test() {
    GPU_ENABLED.store(false, Ordering::Relaxed);
    GPU_ENABLED_TLS.with(|enabled| enabled.set(false));
    crate::vulkan::reset_gpu_broken_for_test();
    // Per-device caches keyed by weight pointer would otherwise hand a later
    // test the buffer of a freed tensor that happened to reuse the address.
    let _ = crate::ops::kernel::vulkan::release_shared_runtimes();
    let _ = crate::vulkan::matmul_q4k::release_shared_runtime();
    let _ = crate::vulkan::matmul_iq::release_shared_runtime();
    let _ = crate::vulkan::matmul_iq4_xs::release_shared_runtime();
    if let Some(Ok(context)) = VULKAN_CONTEXT.get() {
        context.reset_uncertain_for_test();
    }
}

#[cfg(feature = "vulkan")]
pub(crate) fn is_shared_vulkan_context(context: &VulkanContext) -> bool {
    matches!(VULKAN_CONTEXT.get(), Some(Ok(shared)) if std::ptr::eq(shared, context))
}

#[cfg(feature = "vulkan")]
static VULKAN_SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "vulkan")]
extern "C" fn shutdown_vulkan() {
    VULKAN_SHUTTING_DOWN.store(true, Ordering::Release);
    let cleanup = || {
        crate::ops::kernel::vulkan::release_shared_runtimes()?;
        crate::vulkan::matmul_q4k::release_shared_runtime()?;
        crate::vulkan::matmul_iq::release_shared_runtime()?;
        crate::vulkan::matmul_iq4_xs::release_shared_runtime()?;
        if let Some(Ok(context)) = VULKAN_CONTEXT.get() {
            context.shutdown()?;
        }
        Ok::<_, crate::vulkan::VulkanError>(())
    };
    if let Err(error) = cleanup() {
        log::error!("Vulkan shutdown retained resources: {error}");
    }
    // Keep Entry loaded until the driver's own process-exit callbacks finish.
}

#[cfg(feature = "vulkan")]
use std::sync::Mutex;

#[cfg(feature = "vulkan")]
pub fn get_vulkan_context() -> Option<&'static VulkanContext> {
    if !crate::ops::gpu_requested()
        || crate::compute::ComputePolicy::legacy() == crate::compute::ComputePolicy::Cpu
    {
        return None;
    }
    shared_vulkan_context()
        .map_err(|e| {
            eprintln!("[GPU] Vulkan init failed: {e}. Falling back to CPU.");
        })
        .ok()
}

/// Start the device initialization in the background.
///
/// Bringing the Vulkan device up costs about 300 ms on the aarch64 box -- the
/// driver loads its compiler and enumerates the device -- and a session
/// that opens a 12 GB checkpoint has that time to spare. The context is
/// shared, so whoever needs it first waits for the same initialization.
#[cfg(feature = "vulkan")]
pub fn warm_vulkan_context() {
    if !gpu_requested() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("vulkan-init".into())
        .spawn(|| {
            let _ = shared_vulkan_context();
        });
}

/// Device initialization is shared; choosing this device belongs to each session.
#[cfg(feature = "vulkan")]
pub(crate) fn shared_vulkan_context() -> Result<&'static VulkanContext, String> {
    if VULKAN_SHUTTING_DOWN.load(Ordering::Acquire) {
        return Err("Vulkan is shutting down".into());
    }
    // Warmup runs INSIDE the init closure: the driver JITs the compute
    // pipeline on first dispatch (seconds on Meteor Lake), and any thread
    // reaching a dispatch before that completes wedges the watchdog. The
    // OnceLock serializes context creation + warmup across all callers.
    let result =
        VULKAN_CONTEXT.get_or_init(|| match VulkanContext::new().map_err(|e| e.to_string()) {
            Ok(ctx) => {
                eprintln!("[GPU] Warming up Vulkan pipeline (driver JIT)...");
                let t0 = std::time::Instant::now();
                match unsafe { ctx.warmup() } {
                    Ok(()) => {
                        eprintln!("[GPU] Warmup done in {:.1}s", t0.elapsed().as_secs_f64());
                        // Rust statics have no Drop; stop driver workers before its finalizers.
                        extern "C" {
                            fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
                        }
                        if unsafe { atexit(shutdown_vulkan) } != 0 {
                            return Err("cannot register Vulkan process cleanup".into());
                        }
                        Ok(ctx)
                    }
                    Err(e) => {
                        eprintln!("[GPU] Warmup failed: {e}. Falling back to CPU.");
                        crate::vulkan::mark_gpu_broken(&e.to_string());
                        Err(format!("warmup failed: {e}"))
                    }
                }
            }
            Err(e) => Err(e),
        });
    result.as_ref().map_err(Clone::clone)
}

#[cfg(feature = "vulkan")]
pub(crate) fn release_vulkan_weight(weight: &[u8]) {
    if let Some(Ok(context)) = VULKAN_CONTEXT.get() {
        context.release_cached_weight(weight);
    }
}

#[cfg(feature = "wgpu")]
static WGPU_CONTEXT: OnceLock<Result<WgpuContext, String>> = OnceLock::new();

#[cfg(feature = "wgpu")]
static WGPU_INIT_THREAD: std::sync::OnceLock<std::sync::Mutex<Option<WgpuContext>>> =
    std::sync::OnceLock::new();

#[cfg(feature = "wgpu")]
pub fn get_wgpu_context() -> Option<&'static WgpuContext> {
    if !GPU_ENABLED.load(Ordering::Relaxed) {
        return None;
    }

    let cell = WGPU_INIT_THREAD.get_or_init(|| std::sync::Mutex::new(None));
    let mut guard = cell.lock().ok()?;

    if guard.is_none() {
        eprintln!("[GPU] Creating wgpu context via blocking thread...");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                WgpuContext::new_blocking()
            }));
            match result {
                Ok(Ok(ctx)) => {
                    let _ = tx.send(Ok(ctx));
                }
                Ok(Err(e)) => {
                    let _ = tx.send(Err(e.to_string()));
                }
                Err(e) => {
                    let msg = if let Some(s) = e.downcast_ref::<&str>() {
                        s.to_string()
                    } else if let Some(s) = e.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "Unknown panic".to_string()
                    };
                    let _ = tx.send(Err(msg));
                }
            }
        });

        eprintln!("[GPU] Waiting for wgpu init...");
        match rx.recv_timeout(std::time::Duration::from_secs(30)) {
            Ok(Ok(ctx)) => {
                eprintln!("[GPU] Wgpu context created successfully!");
                *guard = Some(ctx);
            }
            Ok(Err(e)) => {
                eprintln!("[GPU] WGPU init failed: {}. Falling back to CPU.", e);
            }
            Err(e) => {
                eprintln!("[GPU] WGPU init timeout: {:?}. Falling back to CPU.", e);
            }
        }
    }

    guard
        .as_ref()
        .map(|ctx| unsafe { std::mem::transmute(ctx) })
}

#[cfg(target_arch = "x86_64")]
fn init_cpu_features() {
    if INIT_DONE.load(Ordering::Relaxed) {
        return;
    }
    let avx = is_x86_feature_detected!("avx");
    let avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let f16c = is_x86_feature_detected!("f16c");
    let avxvnni = is_x86_feature_detected!("avxvnni");
    let avx512_fma = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma");
    let avx512bw = is_x86_feature_detected!("avx512bw");
    let avx512vnni = is_x86_feature_detected!("avx512vnni");
    HAS_AVX.store(avx, Ordering::Relaxed);
    HAS_AVX2_FMA.store(avx2_fma, Ordering::Relaxed);
    HAS_F16C.store(f16c, Ordering::Relaxed);
    HAS_AVXVNNI.store(avxvnni, Ordering::Relaxed);
    HAS_AVX512_FMA.store(avx512_fma, Ordering::Relaxed);
    HAS_AVX512_BW.store(avx512bw, Ordering::Relaxed);
    HAS_AVX512_VNNI.store(avx512vnni, Ordering::Relaxed);
    INIT_DONE.store(true, Ordering::Relaxed);
}

/// AVX (the 256-bit register file). F16C's instructions are VEX-encoded, so
/// they need AVX as well -- but not AVX2: a CPU with F16C and no AVX2 (some
/// of Intel's Pentium parts) can still convert half precision fast.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx() -> bool {
    if !INIT_DONE.load(Ordering::Relaxed) {
        init_cpu_features();
    }
    HAS_AVX.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub const fn has_avx() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx2_fma() -> bool {
    if scalar_mode() {
        return false;
    }
    if !INIT_DONE.load(Ordering::Relaxed) {
        init_cpu_features();
    }
    HAS_AVX2_FMA.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub const fn has_avx2_fma() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_f16c() -> bool {
    if !INIT_DONE.load(Ordering::Relaxed) {
        init_cpu_features();
    }
    HAS_F16C.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub const fn has_f16c() -> bool {
    false
}

/// AVX-VNNI (`vpdpbusd`, CPUID `avx_vnni`): one-instruction int8 dot.
/// Used by the `q8_0::avxvnni` reference kernel and its tests; the
/// production Q8_0 dispatch deliberately stays on AVX2 (see TODO-AVX-VNNI
/// in docs/develop/TODO.md).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avxvnni() -> bool {
    if scalar_mode() {
        return false;
    }
    if !INIT_DONE.load(Ordering::Relaxed) {
        init_cpu_features();
    }
    HAS_AVXVNNI.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub const fn has_avxvnni() -> bool {
    false
}

/// AVX-512F zmm FMA (`vfmadd231ps` on `__m512`): gates the zmm
/// packed-weight matmul kernels (`f32/avx512.rs`, `bf16/avx512.rs`,
/// `f16/avx512.rs`). Needs AVX-512F plus FMA so the shared skeleton can keep
/// using the FMA encoding family. See the SIMD table in
/// `docs/develop/TODO.md`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx512_fma() -> bool {
    if scalar_mode() {
        return false;
    }
    if !INIT_DONE.load(Ordering::Relaxed) {
        init_cpu_features();
    }
    HAS_AVX512_FMA.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub const fn has_avx512_fma() -> bool {
    false
}

/// AVX-512 VNNI (`vpdpbusd` on zmm): 64 int8 products per instruction,
/// four times the ymm AVX-VNNI width. Gates the Q8_0 zmm kernel in
/// `ops/kernel/q8_0/avx512vnni.rs`; see the SIMD table in
/// `docs/develop/TODO.md`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx512_vnni() -> bool {
    if scalar_mode() {
        return false;
    }
    if !INIT_DONE.load(Ordering::Relaxed) {
        init_cpu_features();
    }
    HAS_AVX512_VNNI.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub const fn has_avx512_vnni() -> bool {
    false
}

/// AVX-512BW (byte/word granularity zmm ops). The BF16 zmm kernel needs it
/// for `_mm512_cvtepu16_epi32` (`vpmovzxwd` with a zmm destination).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx512bw() -> bool {
    if scalar_mode() {
        return false;
    }
    if !INIT_DONE.load(Ordering::Relaxed) {
        init_cpu_features();
    }
    HAS_AVX512_BW.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub const fn has_avx512bw() -> bool {
    false
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn has_neon() -> bool {
    !scalar_mode()
}

/// Whether every f32 in `values` is finite.
///
/// A value is finite when its magnitude is below infinity, and that is the
/// test the hardware's comparison makes, so the answer is the one the
/// scalar loop gives: a NaN fails the comparison and an infinity is not
/// below itself.
#[inline]
pub fn all_finite(values: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { all_finite_avx2(values) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return unsafe { all_finite_neon(values) };
    }
    values.iter().all(|value| value.is_finite())
}

/// Whether every value is finite, over the pool's threads.
///
/// A projection carries millions of values, and one thread walks them at a
/// few gigabytes a second: the check was a quarter of the projections'
/// time. The threads of the pool walk them together, and the answer is the
/// one the single-threaded walk gives.
pub fn all_finite_parallel(pool: &crate::core::thread_pool::ComputePool, values: &[f32]) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    let workers = pool.n_threads();
    if workers <= 1 || values.len() < 1 << 16 {
        return all_finite(values);
    }
    let finite = AtomicBool::new(true);
    let seen = &finite;
    let chunk = values.len().div_ceil(workers);
    let values_ptr = values.as_ptr();
    let len = values.len();
    pool.compute(move |worker, _| {
        if !seen.load(Ordering::Relaxed) {
            return;
        }
        let start = worker * chunk;
        let end = (start + chunk).min(len);
        if start >= end {
            return;
        }
        // SAFETY: the workers own the segments they read, and the pool's
        // dispatch finishes before this call returns, so the values are
        // still there.
        let segment = unsafe { std::slice::from_raw_parts(values_ptr.add(start), end - start) };
        if !all_finite(segment) {
            seen.store(false, Ordering::Relaxed);
        }
    });
    finite.load(Ordering::Relaxed)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn all_finite_avx2(values: &[f32]) -> bool {
    use std::arch::x86_64::*;

    let infinity = _mm256_set1_ps(f32::INFINITY);
    let sign = _mm256_set1_ps(-0.0);
    let n8 = values.len() / 8 * 8;
    let mut i = 0;
    while i < n8 {
        let x = _mm256_loadu_ps(values.as_ptr().add(i));
        let magnitude = _mm256_andnot_ps(sign, x);
        let finite = _mm256_cmp_ps(magnitude, infinity, _CMP_LT_OQ);
        if _mm256_movemask_ps(finite) != 0xff {
            return false;
        }
        i += 8;
    }
    while i < values.len() {
        if !values[i].is_finite() {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn all_finite_neon(values: &[f32]) -> bool {
    use std::arch::aarch64::*;

    let infinity = vdupq_n_f32(f32::INFINITY);
    let mut i = 0;
    while i + 4 <= values.len() {
        let x = vld1q_f32(values.as_ptr().add(i));
        let magnitude = vabsq_f32(x);
        let finite = vcltq_f32(magnitude, infinity);
        if vminvq_u32(finite) != u32::MAX {
            return false;
        }
        i += 4;
    }
    while i < values.len() {
        if !values[i].is_finite() {
            return false;
        }
        i += 1;
    }
    true
}

/// Opt-in scalar dispatch for reproducible inference and bitwise Oracle comparisons.
/// Set `RMI_SCALAR=1` before starting the process. This also works in ordinary
/// builds; the `parity-trace` feature is only needed to capture checkpoints.
///
/// The effect is *implicit*: `has_avx2_fma()` / `has_neon()` report
/// `false` while this returns `true`, so every `if has_avx2_fma()`
/// dispatch site (Q8_0 quantizer, silu_mul, softmax, dot, matmuls, …)
/// transparently falls back to its scalar branch. No kernel is changed
/// and no dispatch site needs to know about this function directly.
///
/// The environment variable is read **once, on first call**, and cached
/// for the lifetime of the process. Set it before the process starts
/// (`RMI_SCALAR=1 ./binary …`); flipping it later has no effect. Because
/// std environment variables are process-global and Rust tests run in
/// parallel threads inside one process, tests cannot expect to toggle
/// this per-test — the first caller wins.
#[inline]
pub fn scalar_mode() -> bool {
    static SCALAR: OnceLock<bool> = OnceLock::new();
    SCALAR_DISPATCH.get() || *SCALAR.get_or_init(|| std::env::var_os("RMI_SCALAR").is_some())
}

thread_local! {
    static SCALAR_DISPATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Reference arithmetic for one synchronous graph, without changing other sessions.
pub(crate) struct ScalarDispatchScope {
    previous: bool,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl ScalarDispatchScope {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            previous: SCALAR_DISPATCH.replace(SCALAR_DISPATCH.get() || enabled),
            _thread_bound: std::marker::PhantomData,
        }
    }
}

impl Drop for ScalarDispatchScope {
    fn drop(&mut self) {
        SCALAR_DISPATCH.set(self.previous);
    }
}

#[cfg(test)]
mod scoped_dispatch_tests {
    use super::{scalar_mode, ScalarDispatchScope};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn reference_dispatch_restores_nested_scopes_and_pool_workers() {
        let before = scalar_mode();
        let pool = crate::ComputePool::new(3);
        let visited = AtomicUsize::new(0);
        {
            let _outer = ScalarDispatchScope::new(true);
            {
                let _inner = ScalarDispatchScope::new(false);
                assert!(scalar_mode());
            }
            pool.compute(|_, _| {
                if scalar_mode() {
                    visited.fetch_add(1, Ordering::Relaxed);
                }
            });
            assert_eq!(visited.load(Ordering::Relaxed), 3);
            let chunks = std::sync::Arc::new(AtomicUsize::new(0));
            let seen = chunks.clone();
            pool.compute_with_chunks(17, move |_, _| {
                assert!(scalar_mode());
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(chunks.load(Ordering::Relaxed), 17);
            std::thread::scope(|scope| {
                scope
                    .spawn(|| assert_eq!(scalar_mode(), before))
                    .join()
                    .unwrap();
            });
        }
        assert_eq!(scalar_mode(), before);
        visited.store(0, Ordering::Relaxed);
        pool.compute(|_, _| {
            if scalar_mode() == before {
                visited.fetch_add(1, Ordering::Relaxed);
            }
        });
        assert_eq!(visited.load(Ordering::Relaxed), 3);
        let _ = std::panic::catch_unwind(|| {
            let _scope = ScalarDispatchScope::new(true);
            panic!("unwind the numerical scope");
        });
        assert_eq!(scalar_mode(), before);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub const fn has_neon() -> bool {
    false
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let v = _mm_set1_epi16(bits as i16);
            _mm_cvtss_f32(_mm_cvtph_ps(v))
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "f16c")))]
    {
        half::f16::from_bits(bits).to_f32()
    }
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let fv = _mm_set_ss(v);
            let hv = _mm_cvtps_ph(fv, 0);
            _mm_extract_epi16(hv, 0) as u16
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "f16c")))]
    {
        half::f16::from_f32(v).to_bits()
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    crate::core::tensor::bf16_to_f32(bits)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// Round every f32 in `values` through `f32 -> bf16 -> f32` in place.
/// Used by Breeze to mirror the upstream BF16-quantised activation path
/// while staying on the AVX2/NEON slice-vector paths.
#[inline]
pub fn bf16_round_inplace(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { bf16_round_inplace_avx2(values) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        unsafe { bf16_round_inplace_neon(values) };
        return;
    }
    for v in values.iter_mut() {
        *v = bf16_to_f32(f32_to_bf16(*v));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bf16_round_inplace_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let n8 = values.len() / 8 * 8;
    let mut i = 0;
    while i < n8 {
        let x = _mm256_loadu_ps(values.as_ptr().add(i));
        let bits = _mm256_castps_si256(x);
        // round-to-nearest-even: add (0x7fff + ((bits >> 16) & 1))
        let lsb = _mm256_srli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x00010000)), 16);
        let rounding = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
        let rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, rounding), 16);
        // Reinterpret as f32 with the high 16 bits preserved.
        let bf_bits = _mm256_slli_epi32(rounded, 16);
        let result = _mm256_castsi256_ps(bf_bits);
        _mm256_storeu_ps(values.as_mut_ptr().add(i), result);
        i += 8;
    }
    while i < values.len() {
        values[i] = bf16_to_f32(f32_to_bf16(values[i]));
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn bf16_round_inplace_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;

    let mut i = 0;
    while i + 4 <= values.len() {
        let x = vld1q_f32(values.as_ptr().add(i));
        let bits = vreinterpretq_u32_f32(x);
        let lsb = vshrq_n_u32(vandq_u32(bits, vdupq_n_u32(0x00010000)), 16);
        let rounding = vaddq_u32(vdupq_n_u32(0x7fff), lsb);
        let rounded = vshrq_n_u32(vaddq_u32(bits, rounding), 16);
        let bf_bits = vshlq_n_u32(rounded, 16);
        let result = vreinterpretq_f32_u32(bf_bits);
        vst1q_f32(values.as_mut_ptr().add(i), result);
        i += 4;
    }
    while i < values.len() {
        values[i] = bf16_to_f32(f32_to_bf16(values[i]));
        i += 1;
    }
}

pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        // The kernel declares `avx + f16c`, and the guard has to prove both:
        // F16C's instructions are VEX-encoded, so they need AVX. (The old
        // `has_f16c()` guard let a CPU with F16C but no AVX2 into a kernel
        // that declared `avx2`, and the compiler duly emitted `vbroadcastss
        // ymm` in it -- a SIGILL on exactly those CPUs.)
        if has_avx() && has_f16c() {
            unsafe {
                f32_slice_to_f16_avx2(src, dst);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe {
                f32_slice_to_f16_neon(src, dst);
            }
            return;
        }
    }
    for i in 0..src.len() {
        dst[i] = f32_to_f16(src[i]);
    }
}

/// Bulk decode of a little-endian F16 buffer into F32. The single-lane
/// `f16::from_bits(...).to_f32()` per element is ~3-4 cycles; bulk dispatch
/// uses the same F16C path as `f32_slice_to_f16` and is ~1 cycle/element.
pub fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        // See `f32_slice_to_f16`: the guard has to cover what the kernel
        // declares, and the kernel only needs AVX + F16C.
        if has_avx() && has_f16c() {
            unsafe {
                f16_slice_to_f32_avx2(src, dst);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe {
                f16_slice_to_f32_neon(src, dst);
            }
            return;
        }
    }
    for i in 0..src.len() {
        dst[i] = f16_to_f32(src[i]);
    }
}

#[cfg(target_arch = "x86_64")]
// AVX + F16C is what these two need: `vcvtph2ps` / `vcvtps2ph` are
// VEX-encoded, and the loop itself has no AVX2 instruction in it. The
// declaration has to name exactly that, because the compiler is allowed to
// use every extension it names -- an `avx2` here is what put `vbroadcastss
// ymm` into the code, and the guard in front of it did not promise AVX2.
#[target_feature(enable = "avx", enable = "f16c")]
unsafe fn f16_slice_to_f32_avx2(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 8 <= src.len() {
        // Load 16 bytes (8 f16s) and F16C → 8 f32s.
        let v = _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
        i += 8;
    }
    while i < src.len() {
        dst[i] = f16_to_f32(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn f16_slice_to_f32_neon(src: &[u16], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let mut i = 0;
    while i + 4 <= src.len() {
        let halves = vreinterpret_f16_u16(vld1_u16(src.as_ptr().add(i)));
        vst1q_f32(dst.as_mut_ptr().add(i), vcvt_f32_f16(halves));
        i += 4;
    }
    while i < src.len() {
        dst[i] = f16_to_f32(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn f32_slice_to_f16_neon(src: &[f32], dst: &mut [u16]) {
    use std::arch::aarch64::*;
    let mut i = 0;
    while i + 4 <= src.len() {
        let halves = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src.as_ptr().add(i))));
        vst1_u16(dst.as_mut_ptr().add(i), halves);
        i += 4;
    }
    while i < src.len() {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
// See `f16_slice_to_f32_avx2`: same extensions, same reason.
#[target_feature(enable = "avx", enable = "f16c")]
unsafe fn f32_slice_to_f16_avx2(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src.as_ptr().add(i));
        let h = _mm256_cvtps_ph(v, 0);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_finite_checks_every_lane_and_the_tail() {
        let mut values = [f32::MAX; 17];
        assert!(super::all_finite(&values));
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for i in 0..values.len() {
                values[i] = invalid;
                assert!(!super::all_finite(&values), "accepted {invalid} at {i}");
                values[i] = f32::MAX;
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn legacy_auto_requires_gpu_opt_in_before_initializing() {
        const CHILD: &str = "RMI_LEGACY_GPU_OPT_IN_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert!(!super::gpu_requested());
            assert!(super::VULKAN_CONTEXT.get().is_none());
            let _scope = crate::compute::ComputePolicy::Auto.enter_legacy_scope();
            assert!(super::get_vulkan_context().is_none());
            assert!(super::VULKAN_CONTEXT.get().is_none());
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ops::float::tests::legacy_auto_requires_gpu_opt_in_before_initializing",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_policy_from_a_rayon_worker_fails_loudly() {
        // A rayon worker cannot see the test thread's GPU request, so a
        // policy query there would answer "no GPU" and the caller would
        // silently take the CPU path -- a device-parity test could then pass
        // without ever touching the device. The guard turns that into a
        // failure.
        //
        // This is the negative control: drop `refuse_gpu_policy_from_rayon`
        // and this test fails. The panic message it prints is expected.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("build a one-thread rayon pool");
        let outcome = pool.install(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(super::gpu_requested))
        });
        let payload = outcome
            .err()
            .expect("a rayon worker must not be able to read the GPU policy");
        let message = payload
            .downcast_ref::<&str>()
            .map(|text| (*text).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        assert!(
            message.contains("rayon worker"),
            "the guard must name the rayon worker, got: {message}"
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device; checks cleanup in isolated processes"]
    fn shared_vulkan_context_cleans_up_before_driver_exit() {
        const CHILD: &str = "RMI_VULKAN_EXIT_CHILD";
        if std::env::var_os(CHILD).is_some() {
            static CONTEXT: std::sync::atomic::AtomicPtr<crate::vulkan::VulkanContext> =
                std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
            extern "C" fn audit() {
                let context = CONTEXT.load(std::sync::atomic::Ordering::Relaxed);
                if context.is_null() {
                    return;
                }
                let context = unsafe { &*context };
                // This callback was registered before initialization, so cleanup
                // must precede it just as it must precede the driver's finalizer.
                if context.compute_stats().live_allocation_bytes != 0
                    || super::shared_vulkan_context().is_ok()
                {
                    std::process::abort();
                }
            }
            extern "C" {
                fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
            }
            assert_eq!(unsafe { atexit(audit) }, 0);
            let context = super::shared_vulkan_context().unwrap();
            CONTEXT.store(
                std::ptr::from_ref(context).cast_mut(),
                std::sync::atomic::Ordering::Relaxed,
            );
            context.operator_pipelines().unwrap();
            crate::vulkan::matmul_q4k::matmul_q4_k(
                context,
                &[0; 144],
                &[1.0; 256],
                1,
                256,
                1,
                &mut [0.0],
            )
            .unwrap();
            assert!(context.compute_stats().live_allocation_bytes > 0);
            return;
        }
        for _ in 0..3 {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "ops::float::tests::shared_vulkan_context_cleans_up_before_driver_exit",
                    "--ignored",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child {}\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }

    use super::*;

    #[test]
    fn bf16_conversion_round_trip() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(-2.0), 0xc000);
    }

    #[test]
    fn f16_slice_decode_matches_scalar() {
        let src = [0x0000, 0x3c00, 0xc000, 0x7bff, 0x0001];
        let mut dst = [0.0; 5];
        f16_slice_to_f32(&src, &mut dst);

        for (actual, bits) in dst.into_iter().zip(src) {
            assert_eq!(actual.to_bits(), f16_to_f32(bits).to_bits());
        }
    }

    #[test]
    fn bf16_round_inplace_matches_scalar() {
        let values: Vec<f32> = (0..128).map(|i| (i as f32 * 0.137).sin() * 4.0).collect();
        let mut simd = values.clone();
        let mut scalar = values.clone();
        bf16_round_inplace(&mut simd);
        for v in scalar.iter_mut() {
            *v = bf16_to_f32(f32_to_bf16(*v));
        }
        for (i, (a, b)) in simd.iter().zip(scalar.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "lane {i}: {a} != {b}");
        }
    }

    #[test]
    fn bf16_round_inplace_handles_short_and_unaligned_lengths() {
        for n in 0..20 {
            let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.137).sin() * 4.0).collect();
            let mut simd = values.clone();
            let mut scalar = values.clone();
            bf16_round_inplace(&mut simd);
            for v in scalar.iter_mut() {
                *v = bf16_to_f32(f32_to_bf16(*v));
            }
            for (i, (a, b)) in simd.iter().zip(scalar.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "n={n} lane {i}");
            }
        }
    }

    /// A GPU request belongs to the test thread; a neighboring CPU test must
    /// not inherit it, or its bit-exact comparison silently moves to the
    /// device.
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_request_is_scoped_to_the_test_thread() {
        let _device = gpu_test_guard();
        assert!(!gpu_requested());
        enable_gpu();
        assert!(gpu_requested());
        let neighbor = std::thread::spawn(gpu_requested).join().unwrap();
        assert!(!neighbor, "another thread must not inherit the GPU request");
    }

    /// `ComputePool` workers have to see the same backend as the thread that
    /// dispatches; otherwise a GPU session's rows would be computed on the
    /// CPU while its controller waits for device completions.
    #[cfg(feature = "vulkan")]
    #[test]
    fn compute_pool_copies_the_test_gpu_request_to_workers() {
        let _device = gpu_test_guard();
        enable_gpu();
        let pool = crate::core::thread_pool::ComputePool::new(2);
        let seen = std::sync::Mutex::new(Vec::new());
        pool.compute(|ith, _| seen.lock().unwrap().push((ith, gpu_requested())));
        let mut seen = seen.into_inner().unwrap();
        seen.sort();
        assert_eq!(seen, [(0, true), (1, true)]);
    }
}
