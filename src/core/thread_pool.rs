use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(feature = "vulkan")]
thread_local! {
    static GPU_MATMUL_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "vulkan")]
pub(crate) fn gpu_matmul_disabled() -> bool {
    GPU_MATMUL_DISABLED.get()
}

#[cfg(feature = "vulkan")]
pub(crate) struct GpuMatmulScope {
    previous: bool,
}

#[cfg(feature = "vulkan")]
impl GpuMatmulScope {
    fn set(disabled: bool) -> Self {
        Self {
            previous: GPU_MATMUL_DISABLED.replace(disabled),
        }
    }
}

#[cfg(feature = "vulkan")]
impl Drop for GpuMatmulScope {
    fn drop(&mut self) {
        GPU_MATMUL_DISABLED.set(self.previous);
    }
}

// ============================================================================
// TODO(architecture): Two-pool concurrency model — see below for unification
// direction. Currently the codebase uses two distinct thread scheduling
// systems:
//
//   1. ComputePool (this file): hand-rolled spin-loop + atomics thread pool.
//      Used by LLM prefill/decode and any code path that needs predictable
//      low-latency scheduling. One ComputePool per inference task (Arc-shared
//      within a request), explicit row-partitioned work via (ith, nth).
//
//   2. rayon global pool: third-party library with work-stealing. Still used
//      by audio and diffusion batch loops (qwen3 ASR mel encoder / TTS codec,
//      FunASR VAD, Idol, Breeze, LongCat, Qwen-Image VAE, ...). Vision no
//      longer uses it: qwen3/qwen35 (PR #131) and Unlimited-OCR/SVG keep a
//      ComputePool on the encoder and partition patch extraction/attention
//      with `pool.compute`.
//
// The two pools are kept in lock-step via `app::init_rayon_global_pool(n)` at
// startup (see src/main.rs and src/app/cli.rs), which calls
// `rayon::ThreadPoolBuilder::num_threads(n).build_global()` to size rayon's
// global pool to match the resolved `--threads N`. The server does this too
// (added for Timestral in #181).
//
// ## Current rationale (why two pools, not one)
//   - LLM is the hot path: per-task lifecycle, byte-exact output, no
//     work-stealing reordering. ComputePool gives this for free.
//   - Other parallel work is stateless batch processing: rayon is simpler
//     and avoids boilerplate.
//   - In a CLI run audio/diffusion finishes before LLM prefill starts, so
//     oversubscription is not an issue. In the server two requests can overlap,
//     and the two pools then run 2×N threads.
//
// ## Future unification — preferred direction: migrate audio/diffusion
//    TO ComputePool, NOT LLM to rayon
//   - LLM is the riskiest surface to change (byte-exact requirement,
//     every model goes through it). Migrating LLM would require parity
//     testing across all model variants.
//   - ComputePool's `compute_with_chunks(n, f)` is a drop-in replacement
//     for `(0..n).into_par_iter().for_each(...)` — minimal API churn.
//   - A single pool would remove the `init_rayon_global_pool` workaround and
//     the 2×N oversubscription when two server requests overlap.
//
//   Vision is done. Remaining examples:
//     src/models/qwen3/asr/mel_encoder.rs — mel chunks + F16 projection
//     src/models/qwen3/tts/codec/conv.rs  — codec convolution
//     src/models/funasr/vad.rs, src/models/idol/*, src/models/breeze/*
//
//   Rayon cannot be dropped from Cargo.toml until those paths are migrated.
// ============================================================================

/// How many times a waiter spins before it lets the core go.
///
/// The spin covers the hand-off inside one `compute()` call, where the
/// worker's turn is microseconds away. After that the waiter yields, because a
/// hot spin keeps every participant runnable: a pool with as many
/// participants as the machine has cores then starves the thread that is
/// actually doing the work, and on a shared box it starves the other tenants
/// too. Measured on a 20-core aarch64 box with `--threads 20`, hot spinning cost
/// 29x: 2.4 tok/s against 69 tok/s at 19 threads.
const WAIT_SPINS: usize = 256;

/// How long a worker must stay idle before it parks.
///
/// Waking a parked worker costs tens of microseconds, which would dominate
/// the back-to-back compute calls of an LLM decode step. The workers
/// therefore keep yielding while the pool is only briefly idle and park
/// once the idle period is long enough for the wake-up to be amortized --
/// the AuK device path, for example, leaves the pool untouched for the
/// whole denoise and would otherwise starve its own attention loop of
/// cores.
///
/// It has to stay well below the gap between dispatches of a *device* run,
/// though: a GPU token calls the pool every ~100 ms, so a 250 ms window kept
/// the workers yielding for the whole generation (measured: 1.93 s of system
/// time over a 12 s Vulkan run at `--threads 8`, against 0.45 s at one
/// thread, with the workers never reaching the park). Two milliseconds is
/// still far above the microseconds between CPU decode dispatches, so that
/// path keeps its yield-and-wake latency.
const PARK_AFTER: std::time::Duration = std::time::Duration::from_millis(2);

/// Upper bound on how long a parked worker sleeps before it re-checks the
/// epoch. The dispatcher always signals the condition variable, so this is
/// only a safety net against a lost notification.
const PARK_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(20);

/// How many times an idle worker yields before it reads the clock again.
const WAIT_YIELDS: usize = 64;

/// Wait while `condition` holds, spinning briefly and then yielding the core.
fn wait_while(mut condition: impl FnMut() -> bool) {
    let mut spins = 0;
    while condition() {
        if spins < WAIT_SPINS {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// Identifies one pool so a job can tell which pool it runs under.
///
/// The dispatch lock is not reentrant: a job that dispatches into its own
/// pool blocks forever. The id lets such a caller notice the case and take
/// a serial path instead of deadlocking.
static POOL_IDS: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    /// The pool whose job is running on this thread, if any.
    static ACTIVE_POOL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Marks the pool a job runs under for the rest of the scope.
struct ActivePool {
    previous: usize,
}

impl ActivePool {
    fn enter(id: usize) -> Self {
        Self {
            previous: ACTIVE_POOL.replace(id),
        }
    }
}

impl Drop for ActivePool {
    fn drop(&mut self) {
        ACTIVE_POOL.set(self.previous);
    }
}

pub struct ComputePool {
    n_threads: usize,
    inner: Arc<Inner>,
    threads: Vec<std::thread::JoinHandle<()>>,
    // The workers read one shared job slot until the dispatcher reclaims it.
    dispatch: Mutex<()>,
    /// Which pool this is, so a job can recognise a nested dispatch.
    id: usize,
}

struct Inner {
    call_fn: AtomicUsize,
    call_data: AtomicUsize,
    n_complete: AtomicI32,
    epoch: AtomicU32,
    shutdown: AtomicBool,
    chunk_counter: AtomicI32,
    chunk_barrier: std::sync::atomic::AtomicUsize,
    chunk_n_chunks: std::sync::atomic::AtomicI32,
    /// Parking primitive for idle workers.
    ///
    /// The dispatcher publishes a new epoch and then signals this condition
    /// variable; a worker that has nothing to do parks on it instead of
    /// spinning, so an idle pool does not steal cores from the thread that
    /// is doing the real work.
    park: std::sync::Mutex<()>,
    park_signal: std::sync::Condvar,
    /// Number of workers that are parking or about to park.
    ///
    /// The dispatcher only takes the parking lock when this is nonzero, so
    /// the common case -- a pool that is used back to back -- does not pay
    /// for the parking machinery at all.
    parked: AtomicUsize,
    /// Whether the workers should stay awake while they have nothing to do.
    ///
    /// A parked worker costs tens of microseconds to wake, and a path that
    /// leaves the pool untouched for a whole layer pays that on the host's
    /// next parallel region. The device chain sets this while it runs: the
    /// host has nothing to do between the layers, so the workers may as well
    /// keep their cores.
    keep_warm: AtomicBool,
    /// The pool this worker belongs to.
    ///
    /// The worker marks the pool as the one its job runs under, so a job
    /// that dispatches into its own pool can be detected and avoided.
    id: usize,
    #[cfg(feature = "vulkan")]
    gpu_matmul_disabled: AtomicBool,
    /// Snapshot of the dispatching thread's test-scoped GPU request.
    #[cfg(all(test, feature = "vulkan"))]
    gpu_requested: AtomicBool,
    #[cfg(all(test, feature = "vulkan"))]
    gpu_disabled_workers: AtomicUsize,
}

impl Inner {
    /// Wake the workers that parked while idle.
    ///
    /// The lock is taken before the notification so a worker that is about
    /// to sleep cannot miss it: the worker re-checks the epoch while
    /// holding this lock, and the dispatcher increments the epoch before it
    /// takes the lock.
    /// The lock is only taken when a worker is parking, so a pool that is
    /// used back to back does not pay for the parking machinery.
    fn wake_parked(&self) {
        if self.parked.load(Ordering::Relaxed) == 0 {
            return;
        }
        let _guard = self.park.lock().unwrap_or_else(|error| error.into_inner());
        self.park_signal.notify_all();
    }
}

type CallFn = unsafe fn(usize, usize, usize);

impl ComputePool {
    pub fn new(n_threads: usize) -> Self {
        let id = POOL_IDS.fetch_add(1, Ordering::Relaxed);
        if n_threads <= 1 {
            return ComputePool {
                n_threads: 1,
                inner: Arc::new(Inner {
                    call_fn: AtomicUsize::new(0),
                    call_data: AtomicUsize::new(0),
                    n_complete: AtomicI32::new(1),
                    epoch: AtomicU32::new(0),
                    shutdown: AtomicBool::new(true),
                    chunk_counter: AtomicI32::new(0),
                    chunk_barrier: AtomicUsize::new(0),
                    chunk_n_chunks: AtomicI32::new(0),
                    park: std::sync::Mutex::new(()),
                    park_signal: std::sync::Condvar::new(),
                    parked: AtomicUsize::new(0),
                    keep_warm: AtomicBool::new(false),
                    id,
                    #[cfg(feature = "vulkan")]
                    gpu_matmul_disabled: AtomicBool::new(false),
                    #[cfg(all(test, feature = "vulkan"))]
                    gpu_requested: AtomicBool::new(false),
                    #[cfg(all(test, feature = "vulkan"))]
                    gpu_disabled_workers: AtomicUsize::new(0),
                }),
                threads: Vec::new(),
                dispatch: Mutex::new(()),
                id,
            };
        }

        let inner = Arc::new(Inner {
            call_fn: AtomicUsize::new(0),
            call_data: AtomicUsize::new(0),
            n_complete: AtomicI32::new(n_threads as i32),
            epoch: AtomicU32::new(0),
            shutdown: AtomicBool::new(false),
            chunk_counter: AtomicI32::new(0),
            chunk_barrier: AtomicUsize::new(0),
            chunk_n_chunks: AtomicI32::new(0),
            park: std::sync::Mutex::new(()),
            park_signal: std::sync::Condvar::new(),
            parked: AtomicUsize::new(0),
            keep_warm: AtomicBool::new(false),
            id,
            #[cfg(feature = "vulkan")]
            gpu_matmul_disabled: AtomicBool::new(false),
            #[cfg(all(test, feature = "vulkan"))]
            gpu_requested: AtomicBool::new(false),
            #[cfg(all(test, feature = "vulkan"))]
            gpu_disabled_workers: AtomicUsize::new(0),
        });

        let mut threads = Vec::with_capacity(n_threads - 1);
        let start_barrier = Arc::new(std::sync::Barrier::new(n_threads));
        for tid in 1..n_threads {
            let inner = inner.clone();
            let nt = n_threads;
            let barrier = start_barrier.clone();
            threads.push(std::thread::spawn(move || {
                barrier.wait();
                worker_loop(tid, nt, &inner);
            }));
        }

        start_barrier.wait();

        ComputePool {
            n_threads,
            inner,
            threads,
            dispatch: Mutex::new(()),
            id,
        }
    }

    pub fn n_threads(&self) -> usize {
        self.n_threads
    }

    /// Whether the workers should keep their cores while they are idle.
    ///
    /// A device path that leaves the pool untouched for a whole layer pays
    /// for the wake-up on the host's next parallel region: the workers
    /// park after two milliseconds, and the sparse attention's region then
    /// starts tens of microseconds late per worker. The device chain sets
    /// this while it runs, because the host has nothing to do between the
    /// layers and the workers may as well keep their cores.
    pub fn set_keep_warm(&self, keep_warm: bool) {
        self.inner.keep_warm.store(keep_warm, Ordering::Relaxed);
    }

    /// Whether this thread is running a job of this pool right now.
    ///
    /// `compute` holds a dispatch lock that is not reentrant, so a job that
    /// dispatches into its own pool blocks forever. Code that can run inside
    /// a pool job -- the device weight transpose does -- asks this first and
    /// takes a serial path when the answer is yes.
    pub fn is_dispatching_here(&self) -> bool {
        ACTIVE_POOL.get() == self.id
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn disable_gpu_matmul_for_scope() -> GpuMatmulScope {
        GpuMatmulScope::set(true)
    }

    #[cfg(all(test, feature = "vulkan"))]
    pub(crate) fn clear_gpu_disabled_workers_for_test(&self) {
        self.inner.gpu_disabled_workers.store(0, Ordering::Relaxed);
    }

    #[cfg(all(test, feature = "vulkan"))]
    pub(crate) fn gpu_disabled_workers_for_test(&self) -> usize {
        self.inner.gpu_disabled_workers.load(Ordering::Relaxed)
    }

    /// Dispatch `f(ith, nth)` to each worker in the pool, including the main
    /// thread (as `f(0, n_threads)`). Single-thread pools fall back to a
    /// direct `f(0, 1)` call.
    ///
    /// # Safety contract for the closure
    ///
    /// `f` runs concurrently across workers. The caller MUST ensure that
    /// any `&mut` references (or raw pointers later coerced to `&mut`)
    /// passed into `f` are partitioned disjoint across workers — typically
    /// by deriving a per-worker `&mut [f32]` from `(ith, nth)` via
    /// `row_range` before any SIMD/GPU call.
    ///
    /// Holding a shared `&mut [T]` (or a raw pointer that multiple workers
    /// reuse to construct overlapping `&mut [T]`) is **not safe** under
    /// stacked borrows / tree borrows, even when the actual writes are
    /// kernel-disjoint. See
    /// `docs/develop/PARALLEL_MATMUL_SAFETY.md` §1 for the audited
    /// pattern.
    pub fn compute<F: Fn(usize, usize)>(&self, f: F) {
        let scalar = crate::ops::scalar_mode();
        self.compute_dispatch(|ith, nth| {
            let _numerics = crate::ops::ScalarDispatchScope::new(scalar);
            f(ith, nth);
        });
    }

    /// Take the dispatch slot.
    ///
    /// The lock only serializes the dispatch slot: the state it guards is
    /// re-established per dispatch (the completion counter is reset, and the
    /// dispatcher waits for idle workers before publishing new work), so a
    /// panicking dispatcher must not turn every later dispatch into a poison
    /// panic. A poisoned lock is recovered instead.
    ///
    /// The mutex is **not** reentrant: a job that calls `compute` on the same
    /// pool from inside a worker would deadlock here. The pooled kernels
    /// partition rows instead of re-entering the pool (see
    /// `docs/develop/PARALLEL_MATMUL_SAFETY.md`), so keep it that way -- a
    /// nested dispatch now blocks forever instead of interleaving.
    fn dispatch_guard(&self) -> std::sync::MutexGuard<'_, ()> {
        self.dispatch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn compute_dispatch<F: Fn(usize, usize)>(&self, f: F) {
        if self.n_threads <= 1 {
            #[cfg(all(test, feature = "vulkan"))]
            if gpu_matmul_disabled() {
                self.inner
                    .gpu_disabled_workers
                    .fetch_or(1, Ordering::Relaxed);
            }
            let _active = ActivePool::enter(self.id);
            f(0, 1);
            return;
        }

        let _dispatch = self.dispatch_guard();
        let boxed = Box::new(f);
        let data_ptr = Box::into_raw(boxed) as usize;

        unsafe fn call_closure<F: Fn(usize, usize)>(ith: usize, nth: usize, data: usize) {
            let f = &*(data as *const F);
            f(ith, nth);
        }

        let call_fn = call_closure::<F> as *const () as usize;

        // Wait for all workers to be idle from previous compute
        wait_while(|| self.inner.n_complete.load(Ordering::Acquire) < self.n_threads as i32);
        std::sync::atomic::fence(Ordering::SeqCst);

        // Reset completion counter before publishing new work
        self.inner.n_complete.store(0, Ordering::Relaxed);
        self.inner.call_fn.store(call_fn, Ordering::Relaxed);
        self.inner.call_data.store(data_ptr, Ordering::Relaxed);
        #[cfg(feature = "vulkan")]
        self.inner
            .gpu_matmul_disabled
            .store(gpu_matmul_disabled(), Ordering::Relaxed);
        #[cfg(all(test, feature = "vulkan"))]
        self.inner
            .gpu_requested
            .store(crate::ops::gpu_requested(), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);

        // Publish: epoch increment signals workers to start
        self.inner.epoch.fetch_add(1, Ordering::SeqCst);
        self.inner.wake_parked();

        // Main thread does its share
        #[cfg(all(test, feature = "vulkan"))]
        if gpu_matmul_disabled() {
            self.inner
                .gpu_disabled_workers
                .fetch_or(1, Ordering::Relaxed);
        }
        let _active = ActivePool::enter(self.id);
        unsafe {
            call_closure::<F>(0, self.n_threads, data_ptr);
        }
        self.inner.n_complete.fetch_add(1, Ordering::SeqCst);

        // Wait for all threads to finish
        wait_while(|| self.inner.n_complete.load(Ordering::Acquire) < self.n_threads as i32);
        std::sync::atomic::fence(Ordering::SeqCst);

        unsafe {
            drop(Box::from_raw(data_ptr as *mut F));
        }
    }

    pub fn compute_with_chunks<F: Fn(usize, i32) + Send + Sync + 'static>(
        &self,
        n_chunks: i32,
        f: F,
    ) {
        let scalar = crate::ops::scalar_mode();
        let f = Arc::new(move |ith, chunk| {
            let _numerics = crate::ops::ScalarDispatchScope::new(scalar);
            f(ith, chunk);
        });
        if self.n_threads <= 1 {
            let mut chunk_id = 0;
            let _active = ActivePool::enter(self.id);
            while chunk_id < n_chunks {
                f(0, chunk_id);
                chunk_id += 1;
            }
            return;
        }

        let _dispatch = self.dispatch_guard();
        wait_while(|| self.inner.n_complete.load(Ordering::Acquire) < self.n_threads as i32);
        std::sync::atomic::fence(Ordering::SeqCst);

        self.inner.n_complete.store(0, Ordering::Relaxed);

        let barrier = Arc::new(std::sync::Barrier::new(self.n_threads));
        let mut handles = Vec::with_capacity(self.n_threads - 1);
        #[cfg(all(test, feature = "vulkan"))]
        let gpu_requested = crate::ops::gpu_requested();
        for tid in 1..self.n_threads {
            let barrier = barrier.clone();
            let inner = self.inner.clone();
            let f = f.clone();
            let handle = std::thread::spawn(move || {
                barrier.wait();
                #[cfg(all(test, feature = "vulkan"))]
                {
                    crate::ops::float::mark_compute_pool_worker();
                    crate::ops::float::set_thread_gpu_requested(gpu_requested);
                }
                let _active = ActivePool::enter(inner.id);
                let mut chunk_id = inner.chunk_counter.fetch_add(1, Ordering::Relaxed);
                loop {
                    if chunk_id >= n_chunks {
                        break;
                    }
                    f(tid, chunk_id);
                    chunk_id = inner.chunk_counter.fetch_add(1, Ordering::Relaxed);
                }
            });
            handles.push(handle);
        }

        self.inner.call_fn.store(0, Ordering::Relaxed);
        self.inner.call_data.store(0, Ordering::Relaxed);
        self.inner.chunk_counter.store(0, Ordering::Relaxed);
        self.inner
            .chunk_barrier
            .store(Arc::as_ptr(&barrier) as usize, Ordering::Relaxed);
        self.inner.chunk_n_chunks.store(n_chunks, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);

        self.inner.epoch.fetch_add(1, Ordering::SeqCst);
        self.inner.wake_parked();

        wait_while(|| self.inner.n_complete.load(Ordering::Acquire) < (self.n_threads - 1) as i32);

        barrier.wait();

        let mut chunk_id = self.inner.chunk_counter.fetch_add(1, Ordering::Relaxed);
        let _active = ActivePool::enter(self.id);
        loop {
            if chunk_id >= n_chunks {
                break;
            }
            f(0, chunk_id);
            chunk_id = self.inner.chunk_counter.fetch_add(1, Ordering::Relaxed);
        }

        self.inner.n_complete.fetch_add(1, Ordering::SeqCst);

        wait_while(|| self.inner.n_complete.load(Ordering::Acquire) < self.n_threads as i32);
        std::sync::atomic::fence(Ordering::SeqCst);

        self.inner.call_fn.store(0, Ordering::Relaxed);
        self.inner.call_data.store(0, Ordering::Relaxed);
        self.inner.chunk_barrier.store(0, Ordering::Relaxed);
        self.inner.chunk_n_chunks.store(0, Ordering::Relaxed);

        for h in handles {
            let _ = h.join();
        }
    }

    pub fn next_chunk(&self) -> i32 {
        0
    }
}

impl Drop for ComputePool {
    fn drop(&mut self) {
        wait_while(|| self.inner.n_complete.load(Ordering::Acquire) < self.n_threads as i32);
        self.inner.n_complete.store(0, Ordering::Relaxed);
        self.inner.shutdown.store(true, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);
        self.inner.epoch.fetch_add(1, Ordering::SeqCst);
        self.inner.wake_parked();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn worker_loop(tid: usize, n_threads: usize, inner: &Inner) {
    #[cfg(all(test, feature = "vulkan"))]
    crate::ops::float::mark_compute_pool_worker();
    let mut my_epoch: u32 = 0;
    loop {
        // An idle worker must not hold a core. The chunked path spawns
        // `n_threads - 1` fresh threads per call, so a hot-spinning worker
        // competes with the very threads the call is waiting for. The spin
        // covers the hand-off inside one `compute()` call; past the yield
        // window the worker parks, so a pool that is not being used (the AuK
        // device path runs its projections on the GPU) does not steal cores
        // from the thread that is actually computing.
        let mut spins = 0;
        let mut yields = 0;
        let idle_since = std::time::Instant::now();
        while inner.epoch.load(Ordering::Acquire) == my_epoch {
            if inner.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < WAIT_SPINS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            // Yield while the pool is only briefly idle: the next compute
            // call is usually microseconds away and a parked worker would
            // cost more to wake than the yield does. The clock is only read
            // once every `WAIT_YIELDS` rounds, so the yield loop itself
            // stays cheap.
            if yields == 0 {
                if idle_since.elapsed() < PARK_AFTER {
                    yields = WAIT_YIELDS;
                }
            }
            if yields > 0 {
                yields -= 1;
                std::thread::yield_now();
                continue;
            }
            if inner.keep_warm.load(Ordering::Relaxed) {
                // The pool is expected to be used again soon, so the worker
                // keeps its core instead of parking: waking a parked worker
                // costs tens of microseconds, which is more than the
                // attention's parallel region saves.
                yields = WAIT_YIELDS;
                continue;
            }
            // Park until the dispatcher publishes a new epoch. The epoch is
            // re-checked under the lock, so a notification cannot be lost.
            inner.parked.fetch_add(1, Ordering::Relaxed);
            let guard = inner.park.lock().unwrap_or_else(|error| error.into_inner());
            if inner.epoch.load(Ordering::Acquire) != my_epoch
                || inner.shutdown.load(Ordering::Acquire)
            {
                drop(guard);
                inner.parked.fetch_sub(1, Ordering::Relaxed);
                break;
            }
            let _ = inner
                .park_signal
                .wait_timeout(guard, PARK_TIMEOUT)
                .unwrap_or_else(|error| error.into_inner());
            inner.parked.fetch_sub(1, Ordering::Relaxed);
        }
        my_epoch = inner.epoch.load(Ordering::Acquire);
        if inner.shutdown.load(Ordering::Acquire) {
            return;
        }

        let call_fn = inner.call_fn.load(Ordering::Acquire);
        let call_data = inner.call_data.load(Ordering::Acquire);
        if call_fn != 0 {
            #[cfg(feature = "vulkan")]
            let gpu_matmul_disabled = inner.gpu_matmul_disabled.load(Ordering::Acquire);
            #[cfg(all(test, feature = "vulkan"))]
            if gpu_matmul_disabled {
                if let Some(worker_bit) = 1usize.checked_shl(tid as u32) {
                    inner
                        .gpu_disabled_workers
                        .fetch_or(worker_bit, Ordering::Relaxed);
                }
            }
            #[cfg(feature = "vulkan")]
            let _gpu_matmul_scope = GpuMatmulScope::set(gpu_matmul_disabled);
            #[cfg(all(test, feature = "vulkan"))]
            crate::ops::float::set_thread_gpu_requested(
                inner.gpu_requested.load(Ordering::Acquire),
            );
            let f: CallFn = unsafe { std::mem::transmute(call_fn) };
            let _active = ActivePool::enter(inner.id);
            unsafe {
                f(tid, n_threads, call_data);
            }
        }

        inner.n_complete.fetch_add(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// A device run calls the pool about once per token -- every ~100 ms --
    /// so an idle worker has to park well inside that window or it yields for
    /// the whole generation. With `PARK_AFTER` back at 250 ms this fails, and
    /// the same Vulkan run cost about 1.5 s of extra system time.
    #[test]
    fn idle_workers_park_within_a_device_dispatch_interval() {
        let pool = ComputePool::new(4);
        // One dispatch, so every worker has seen an epoch and entered the
        // idle loop.
        pool.compute(|_, _| {});
        // The parked count dips while a parked worker wakes on `PARK_TIMEOUT`
        // and re-parks, so poll instead of sampling once.
        let deadline = std::time::Instant::now() + Duration::from_millis(200);
        while pool.inner.parked.load(Ordering::Relaxed) != 3 {
            assert!(
                std::time::Instant::now() < deadline,
                "the workers have not parked 200 ms after going idle \
                 (PARK_AFTER = {} ms)",
                PARK_AFTER.as_millis()
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn single_thread_pool_drops_without_spinning() {
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let pool = ComputePool::new(1);
            pool.compute(|ith, nth| assert_eq!((ith, nth), (0, 1)));
            drop(pool);
            tx.send(()).unwrap();
        });

        rx.recv_timeout(Duration::from_secs(1))
            .expect("single-thread ComputePool::drop timed out");
        handle.join().unwrap();
    }

    #[test]
    fn chunks_begin_at_zero_and_execute_exactly_once() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let worker_seen = Arc::clone(&seen);
        ComputePool::new(2).compute_with_chunks(7, move |_thread, chunk| {
            worker_seen.lock().unwrap().push(chunk);
        });

        let mut seen = seen.lock().unwrap().clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..7).collect::<Vec<_>>());
    }

    #[test]
    fn concurrent_dispatches_keep_their_own_work() {
        let pool = ComputePool::new(4);
        let ready = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..128 {
                    let calls = AtomicUsize::new(0);
                    ready.wait();
                    pool.compute(|_, _| {
                        calls.fetch_add(1, Ordering::Relaxed);
                    });
                    assert_eq!(calls.load(Ordering::Relaxed), pool.n_threads());
                }
            });
            scope.spawn(|| {
                for _ in 0..128 {
                    let calls = Arc::new(AtomicUsize::new(0));
                    let worker_calls = Arc::clone(&calls);
                    ready.wait();
                    pool.compute_with_chunks(8, move |_, _| {
                        worker_calls.fetch_add(1, Ordering::Relaxed);
                    });
                    assert_eq!(calls.load(Ordering::Relaxed), 8);
                }
            });
        });
    }
}
