//! Measure the fixed cost of one `ComputePool` dispatch.
//!
//! TODO-052's argument is that a decode step pays the dispatch cost hundreds
//! of times per token, and that this cost -- not the arithmetic -- decides
//! whether a projection deserves a dispatch of its own. The number behind
//! that argument was measured on one aarch64 host; this tool measures it on
//! whatever host it runs on, so the claim can be re-checked instead of
//! quoted.
//!
//! The closure does no work, so what is left is the dispatch itself: waking
//! the workers, the hand-off, and the tail effect of waiting for the last
//! one. A group of eight projections in one dispatch pays that cost once
//! instead of eight times, which is the trade TODO-052 is about.
//!
//! Usage:
//!   cargo run --release --example pool_dispatch_bench [threads] [rounds]

use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let threads: usize = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let rounds: usize = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(20_000);

    let pool = rust_model_inference::core::thread_pool::ComputePool::new(threads);

    // Warm up: the first dispatches pay the worker wake-up, and the pages the
    // workers touch are not faulted in yet.
    for _ in 0..1_000 {
        pool.compute(|_, _| {});
    }

    // One dispatch per call.
    let start = Instant::now();
    for _ in 0..rounds {
        pool.compute(|_, _| {});
    }
    let single = start.elapsed().as_secs_f64() / rounds as f64;

    // Eight projections in one dispatch: the same closure body, called eight
    // times inside a single dispatch.
    let start = Instant::now();
    for _ in 0..rounds {
        pool.compute(|_, _| {
            for _ in 0..8 {
                std::hint::black_box(());
            }
        });
    }
    let grouped = start.elapsed().as_secs_f64() / rounds as f64;

    println!("threads={threads} rounds={rounds}");
    println!("one dispatch         {:>10.3} us", single * 1e6);
    println!("eight in one dispatch {:>10.3} us", grouped * 1e6);
    println!(
        "saved per group      {:>10.3} us",
        (single * 8.0 - grouped) * 1e6
    );
}
