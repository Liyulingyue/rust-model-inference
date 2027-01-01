//! The GPU request belongs to the test thread.
//!
//! The integration test binaries link the library without `cfg(test)`, so the
//! process-wide flag that `enable_gpu` sets would drag every CPU-only test
//! of the same binary onto the device: a bit-exact comparison would then
//! compare GPU numerics against CPU numerics, and the failing set would
//! change with the scheduling. The unit-test build already scopes the request
//! to the test thread; these tests say the same thing about the integration
//! build, which is the build that has to run on a device machine.
//!
//! They need no device and no weights: they are about the request, not about
//! the device.

#[cfg(feature = "vulkan")]
use rust_model_inference::core::thread_pool::ComputePool;
use rust_model_inference::ops::enable_gpu_for_this_thread;
use rust_model_inference::ops::gpu_requested;

/// A GPU test must not drag the CPU tests of its own binary onto the device.
#[test]
fn the_gpu_request_stays_inside_the_test_thread() {
    let _device = enable_gpu_for_this_thread();
    assert!(gpu_requested());
    let neighbor = std::thread::spawn(gpu_requested).join().unwrap();
    assert!(!neighbor, "another thread must not inherit the GPU request");
}

/// The request ends with the guard, so the next test on this thread starts
/// on the CPU path.
#[test]
fn the_gpu_request_ends_with_its_guard() {
    {
        let _device = enable_gpu_for_this_thread();
        assert!(gpu_requested());
    }
    assert!(!gpu_requested());
}

/// The `ComputePool` workers have to see the same backend as the thread that
/// dispatches; otherwise a GPU session's rows would be computed on the CPU
/// while its controller waits for device completions.
///
/// The pool copies the request to its workers only in the Vulkan build, so
/// without that feature the workers stay on the CPU path.
#[cfg(feature = "vulkan")]
#[test]
fn the_pool_workers_inherit_the_thread_scoped_request() {
    let _device = enable_gpu_for_this_thread();
    let pool = ComputePool::new(2);
    let seen = std::sync::Mutex::new(Vec::new());
    pool.compute(|ith, _| seen.lock().unwrap().push((ith, gpu_requested())));
    let mut seen = seen.into_inner().unwrap();
    seen.sort();
    assert_eq!(seen, [(0, true), (1, true)]);
}
