//! Measure the fixed cost of one `ComputePool` dispatch, and what it is in
//! the decode path.
//!
//! TODO-052's argument is that a decode step pays the dispatch cost hundreds
//! of times per token, and that this cost -- not the arithmetic -- decides
//! whether a projection deserves a dispatch of its own. The number behind
//! that argument was measured on one aarch64 host; this tool measures it on
//! whatever host it runs on, so the claim can be re-checked instead of
//! quoted.
//!
//! Two things are measured, and they are measured **interleaved**, in one
//! loop, for one reason: the noise on this class of measurement is one-sided.
//! A CPU that is still ramping gives the first measurement a worse clock than
//! the last, and a mean over the repetitions hides that entirely -- the
//! same configuration measured 2 us and 29 us on the smallest shape until
//! the minimum replaced the mean. Interleaving means a drift in the machine
//! state hits both halves equally, and the minimum is the run closest to the
//! machine's real capability (the rule `scripts/thread-sweep.sh` follows).
//!
//! The two halves:
//!
//! * an **empty** dispatch -- the pool's own fixed cost, nothing else;
//! * a **real** projection dispatch -- one Q8_0 projection through
//!   `PreparedRows::matmul_group`, which is the decode path.
//!
//! The difference is the dispatch's share of a projection, and the grouping
//! question follows from it: a group pays the fixed cost once, so grouping
//! four projections saves three of them -- but only if the projections are
//! small enough that the fixed cost is a noticeable part of one.
//!
//! Usage:
//!   cargo run --profile release-fast --example pool_dispatch_bench [threads] [rounds]

use std::time::Instant;

use rust_model_inference::core::tensor::GGMLType;
use rust_model_inference::core::thread_pool::ComputePool;
use rust_model_inference::ops::kernel::{QuantizedTensor, Weight};

/// A synthetic Q8_0 weight: one f16 scale plus 32 i8 per 32 values.
fn q8_0_bytes(n_in: usize, n_out: usize) -> Vec<u8> {
    let blocks = n_in * n_out / 32;
    let mut bytes = Vec::with_capacity(blocks * 34);
    for block in 0..blocks {
        bytes.extend_from_slice(&rust_model_inference::ops::f32_to_f16(0.01).to_le_bytes());
        for lane in 0..32 {
            bytes.push((((block * 32 + lane) * 7 % 127) as i8) as u8);
        }
    }
    bytes
}

fn main() {
    let mut args = std::env::args().skip(1);
    let threads: usize = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let rounds: usize = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2_000);

    let pool = ComputePool::new(threads);

    // The projection shapes the measurement covers: negligible work, a small
    // model's projection, a large model's projection. The weights borrow the
    // byte buffers, so the buffers outlive them.
    let shapes = [(32usize, 8usize), (1024, 1024), (2048, 2048)];
    let mut byte_sets: Vec<Vec<u8>> = shapes
        .iter()
        .map(|(n_in, n_out)| q8_0_bytes(*n_in, *n_out))
        .collect();
    let weights: Vec<(usize, usize, Weight<'_>)> = shapes
        .iter()
        .zip(&byte_sets)
        .map(|((n_in, n_out), bytes)| {
            (
                *n_in,
                *n_out,
                Weight::from_quantized(QuantizedTensor::from_bytes(
                    bytes,
                    GGMLType::Q8_0,
                    *n_in,
                    *n_out,
                )),
            )
        })
        .collect();

    // Warm up: the first dispatches pay the worker wake-up, and the pages the
    // workers touch are not faulted in yet.
    for _ in 0..1_000 {
        pool.compute(|_, _| {});
    }

    let mut empty = f64::INFINITY;
    let mut projections: Vec<Vec<f64>> = vec![vec![f64::INFINITY; rounds]; shapes.len()];
    let mut outputs: Vec<Vec<f32>> = weights
        .iter()
        .map(|(_, n_out, _)| vec![0.0f32; *n_out])
        .collect();
    // The activation scratch the quantised path needs: one Q8_0 byte per
    // input value and one scale per 32 of them.
    let mut q8_bufs: Vec<Vec<u8>> = shapes.iter().map(|(n_in, _)| vec![0u8; *n_in]).collect();
    let mut scale_bufs: Vec<Vec<f32>> = shapes
        .iter()
        .map(|(n_in, _)| vec![0.0f32; n_in.div_ceil(32)])
        .collect();

    for round in 0..rounds {
        // The empty dispatch.
        let start = Instant::now();
        pool.compute(|_, _| {});
        empty = empty.min(start.elapsed().as_secs_f64());

        // One real projection per shape, in the same loop, so a clock ramp
        // hits them the same way.
        for (index, (n_in, _, weight)) in weights.iter().enumerate() {
            let input: Vec<f32> = (0..*n_in).map(|i| (i as f32 * 0.011).cos()).collect();
            let output = &mut outputs[index][..];
            let start = Instant::now();
            weight.quantize_and_matmul_with_scratch(
                &input,
                &mut Vec::new(),
                &mut q8_bufs[index],
                &mut scale_bufs[index],
                output,
                &pool,
            );
            let elapsed = start.elapsed().as_secs_f64();
            let slot = &mut projections[index][round];
            *slot = elapsed;
        }
    }

    println!("threads={threads} rounds={rounds}");
    println!("empty dispatch         {:>10.3} us", empty * 1e6);
    for (index, (n_in, n_out, _)) in weights.iter().enumerate() {
        let mut best = f64::INFINITY;
        for value in &projections[index] {
            best = best.min(*value);
        }
        println!("projection {n_in:>5}x{n_out:<5}    {:>10.3} us", best * 1e6);
    }
}
