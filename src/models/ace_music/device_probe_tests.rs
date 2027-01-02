//! Where one token of the looped language model goes (TODO-143, step 1).
//!
//! ```sh
//! RMI_ACE_MUSIC_MODEL=<package>.gguf \
//!   cargo test --profile release-fast --features vulkan --lib ace_music::device_probe_tests -- \
//!   --ignored --nocapture
//! ```
//!
//! The loop runs 32 logical visits over 24 physical layers per token. On the
//! device the visits are forward passes the device path already has kernels
//! for; what is new is the injection at the start of each core block (two
//! per token), which today runs on the host. The designs differ in what they
//! pay for it:
//!
//! * the **whole graph** records the 32 visits into one command buffer and
//!   makes the injection a device operator: a token costs the forward passes
//!   and one submission;
//! * the **cut** design records the visits between two injections into one
//!   command buffer and injects on the host in between: a token pays the
//!   forward passes plus, per cut, one more submission and one read-back /
//!   inject / upload round trip;
//! * **one submission per visit** -- the design the TODO asked about -- pays
//!   a boundary per visit as well. Nothing runs on the host per visit, so
//!   nothing needs it; it is projected for the comparison.
//!
//! This probe measures the three pieces separately, on the real trunk: the
//! CPU loop as it runs today, a plain device forward of the same 24 physical
//! layers (the forward passes, without the loop), and the submission and
//! round-trip costs on their own.
//!
//! Two things the probe has to get right:
//!
//! * the round trip is measured on a **device-local** arena. The session
//!   picks that kind for a dense trunk (its `host_routed` is false when no
//!   layer routes a mixture through the host), and on it a read is a
//!   recorded copy, a submission and a fence -- not the host `memcpy` it is
//!   on a mapped arena. Both kinds are measured; the device-local one is
//!   what the loop would pay.
//! * every timed number follows a call of the same shape that is thrown
//!   away: the session's first forward compiles the pipelines, and the CPU
//!   loop's first call does its lazy set-up.
//!
//! What it does **not** measure: the loop's write projection (`compute
//! write`) and the injection as a device operator. The first is one
//! `n_embd x n_embd` projection per token, small next to a layer; the second
//! exists only in the whole-graph design. The plain forward is not the loop
//! either -- it has no second core pass and no injection -- so its greedy
//! tokens are not compared with the CPU loop's.

use crate::core::scratchpad::KvCache;
use crate::core::thread_pool::ComputePool;
use crate::models::qwen35::trunk::session::HybridTrunkModel;
use crate::models::qwen35::trunk::{Qwen35Config, Qwen35Scratchpad};

use super::session::AceMusicModel;

/// The chat prompt `session_tests` uses: the upstream's system turn, the
/// caption, the lyric line and the assistant's opening.
const PROMPT: &[u32] = &[
    248045, 8678, 198, 2, 28103, 198, 30097, 7455, 40355, 10885, 3018, 383, 279, 2574, 4530, 25,
    248046, 198, 248045, 846, 198, 2, 36356, 198, 64, 7948, 42606, 16488, 271, 2, 15482, 2147, 198,
    58, 54431, 278, 60, 198, 248046, 198, 248045, 74455, 198,
];

/// The decode steps that count; the ones before them warm the pipelines.
const DECODE_STEPS: usize = 16;
const WARMUP: usize = 3;

/// How many times the submission and the round trip are repeated.
const BOUNDARY_REPEATS: usize = 200;

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.total_cmp(right));
    sorted[sorted.len() / 2]
}

fn argmax(logits: &[f32]) -> u32 {
    let (index, _) = logits
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .expect("the logits are not empty");
    index as u32
}

fn summary(values: &[f64]) -> String {
    let min = values.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    format!(
        "median {:.1} (min {:.1}, max {:.1})",
        median(values),
        min,
        max
    )
}

/// A decode step's input: the token's embedding in the scratchpad's `x`.
fn embed_one(model: &AceMusicModel<'_>, scratch: &mut Qwen35Scratchpad, token: u32) {
    let hidden = model.trunk().embed_tokens(&[token]).expect("the embedding");
    scratch.x[..hidden.len()].copy_from_slice(&hidden);
}

/// One CPU prefill of the prompt from a fresh cache: its time, and the
/// cache, the scratchpad and the logits the decode continues from.
#[allow(clippy::type_complexity)]
fn cpu_prefill(
    model: &mut AceMusicModel<'_>,
    config: &Qwen35Config,
    capacity: usize,
    pool: &ComputePool,
    prompt_hidden: &[f32],
    positions: &[[usize; 4]],
) -> (f64, KvCache, Qwen35Scratchpad, Vec<f32>) {
    let rows = prompt_hidden.len() / config.n_embd;
    let mut kv_cache = KvCache::new_f32(config.n_layer, capacity, config.n_embd_gqa());
    let mut scratch = Qwen35Scratchpad::new(config, rows);
    scratch.x[..prompt_hidden.len()].copy_from_slice(prompt_hidden);
    let started = std::time::Instant::now();
    let logits = model
        .forward_at(rows, 0, &mut kv_cache, &mut scratch, pool, positions)
        .expect("the CPU prefill");
    (
        started.elapsed().as_secs_f64() * 1e3,
        kv_cache,
        scratch,
        logits,
    )
}

/// One read-back / inject / upload of a single row, on the given arena.
/// Returns the round trip's time, the host inject's share of it, and the
/// submissions it made.
fn injection_round_trip(
    context: &crate::vulkan::VulkanContext,
    ops: &crate::vulkan::ops::Qwen3Ops<'_>,
    state_region: crate::vulkan::ops::ArenaRegion,
    write: &[f32],
    decay: &[f32],
) -> (f64, f64, u64) {
    let submissions_before = context.submission_count();
    let started = std::time::Instant::now();
    let mut state = vec![0.0f32; decay.len()];
    ops.read_f32_into(state_region, &mut state)
        .expect("the read-back");
    let inject_started = std::time::Instant::now();
    super::inject(&mut state, write, decay, Some(1e-6)).expect("the injection");
    let inject_us = inject_started.elapsed().as_micros() as f64;
    ops.write_f32(state_region, &state).expect("the upload");
    (
        started.elapsed().as_micros() as f64,
        inject_us,
        context.submission_count() - submissions_before,
    )
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL and a physical Vulkan device"]
fn the_looped_lm_where_one_token_goes() {
    use crate::vulkan::ops::TokenCommands;
    use crate::vulkan::qwen35::Qwen35VulkanSession;

    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let mut model = AceMusicModel::from_source(source.as_ref()).unwrap();
    let context = crate::vulkan::leaked_test_context();
    assert!(
        !context.is_software_icd(),
        "the probe measures a real device"
    );

    let threads: usize = std::env::var("RMI_ACE_PROBE_THREADS")
        .ok()
        .and_then(|value| value.parse().ok())
        // The CLI's pool on this class of machine prints "compute pool: 8
        // threads"; the baseline is taken with the same size.
        .unwrap_or(8);
    let capacity = 64;
    model.set_capacity(capacity);
    let config = model.trunk().config.clone();
    let n_embd = config.n_embd;
    let physical = model.trunk().layers.len();
    let visits = config.n_layer;
    let pool = ComputePool::new(threads);
    let prompt_rows = PROMPT.len();
    let positions: Vec<[usize; 4]> = (0..prompt_rows)
        .map(|index| [index, index, index, 0])
        .collect();
    let prompt_hidden = model.trunk().embed_tokens(PROMPT).unwrap();

    // ---- The CPU loop, as it runs today. The first prefill is thrown away:
    // it includes the loop's lazy set-up.
    let _ = cpu_prefill(
        &mut model,
        &config,
        capacity,
        &pool,
        &prompt_hidden,
        &positions,
    );
    let (cpu_prefill_ms, mut kv_cache, mut scratch, mut logits) = cpu_prefill(
        &mut model,
        &config,
        capacity,
        &pool,
        &prompt_hidden,
        &positions,
    );
    let mut cpu_decode_us = Vec::with_capacity(DECODE_STEPS);
    for step in 0..DECODE_STEPS + WARMUP {
        let token = argmax(&logits);
        let position = prompt_rows + step;
        embed_one(&model, &mut scratch, token);
        let started = std::time::Instant::now();
        logits = model
            .forward_at(
                1,
                position,
                &mut kv_cache,
                &mut scratch,
                &pool,
                &[[position, position, position, 0]],
            )
            .unwrap();
        if step >= WARMUP {
            cpu_decode_us.push(started.elapsed().as_micros() as f64);
        }
    }

    // Printed before the device part, so the CPU numbers survive a device
    // that refuses the trunk.
    eprintln!(
        "[ace-lm-probe] device: {} | threads: {threads} | capacity {capacity} | \
         {physical} physical layers, {visits} visits/token, n_embd {n_embd}, vocab {}",
        context.device_name(),
        config.vocab_size
    );
    eprintln!(
        "[ace-lm-probe] prefill of {prompt_rows} rows: CPU loop {:.1} ms",
        cpu_prefill_ms
    );
    eprintln!(
        "[ace-lm-probe] decode, us/token: CPU loop ({} visits) {}",
        visits,
        summary(&cpu_decode_us)
    );

    // ---- A plain device forward of the same trunk: the 24 physical layers
    // once, which is the loop's forward work without the second core pass.
    // The session refuses the looped trunk (its visit count is not the cache
    // layout), so it gets the stack with the loop's expansion undone.
    let plain = model.trunk_as_plain_stack();
    assert_eq!(plain.config.n_layer, physical);
    let mut gpu = Qwen35VulkanSession::try_new_with_kv(
        plain, capacity, capacity, context, None, None, 0, false, false, false,
    )
    .expect("the device session must build")
    .expect("the trunk is eligible for the device; the reason was printed above");
    // The warm-up: the same prefill, thrown away (it compiles the pipelines),
    // then the cache is cleared for the timed one.
    drop(
        gpu.forward_chunk(&prompt_hidden, 0, &positions, prompt_rows)
            .unwrap(),
    );
    gpu.reset().unwrap();
    let started = std::time::Instant::now();
    let mut logits_gpu = {
        let result = gpu
            .forward_chunk(&prompt_hidden, 0, &positions, prompt_rows)
            .unwrap();
        result.logits.to_vec()
    };
    gpu.commit_token();
    let device_prefill_ms = started.elapsed().as_secs_f64() * 1e3;
    let mut device_decode_us = Vec::with_capacity(DECODE_STEPS);
    // The submissions one plain `forward_token` makes on its own: the
    // device path may already sync inside a forward, and that is part of
    // what the loop would inherit.
    let mut submissions_per_token = Vec::with_capacity(DECODE_STEPS);
    for step in 0..DECODE_STEPS + WARMUP {
        let token = argmax(&logits_gpu);
        let position = prompt_rows + step;
        let hidden = model.trunk().embed_tokens(&[token]).unwrap();
        let submissions_before = context.submission_count();
        let started = std::time::Instant::now();
        let next = {
            let result = gpu
                .forward_token(&hidden, position, [position, position, position, 0])
                .unwrap();
            result.logits.to_vec()
        };
        gpu.commit_token();
        logits_gpu = next;
        if step >= WARMUP {
            device_decode_us.push(started.elapsed().as_micros() as f64);
            submissions_per_token.push(context.submission_count() - submissions_before);
        }
    }

    // ---- The submission boundary: an empty command buffer, submitted and
    // waited for. It is the floor every extra submission pays.
    let mut submit_us = Vec::with_capacity(BOUNDARY_REPEATS);
    for repeat in 0..BOUNDARY_REPEATS + WARMUP {
        let started = std::time::Instant::now();
        let commands = TokenCommands::begin(context).unwrap();
        commands.submit_and_wait().unwrap();
        if repeat >= WARMUP {
            submit_us.push(started.elapsed().as_micros() as f64);
        }
    }

    // ---- The injection's round trip at the decode shape: one row of
    // `n_embd` read back, `inject` on the host, written up again. The arena
    // is a small one of its own (the session's is private), of the kind the
    // session picks for a dense trunk: device-local on a discrete device,
    // where both transfers are a recorded copy plus a submission. The
    // mapped kind is measured too, for the comparison.
    let write = vec![0.5f32; n_embd];
    let decay = vec![0.9f32; n_embd];
    let mut cursor = 0;
    let state_region = crate::vulkan::ops::f32_region(&mut cursor, n_embd).unwrap();
    let arena_size = cursor.max(64 * 1024);
    let device_local =
        crate::vulkan::ops::Qwen3Ops::new_device_local_with_size(context, arena_size, 2).unwrap();
    let mapped = crate::vulkan::ops::Qwen3Ops::new_with_size(context, arena_size, 2).unwrap();
    let mut round_trip_us = Vec::with_capacity(BOUNDARY_REPEATS);
    let mut inject_us = Vec::with_capacity(BOUNDARY_REPEATS);
    let mut mapped_round_trip_us = Vec::with_capacity(BOUNDARY_REPEATS);
    let mut round_trip_submissions = 0;
    for repeat in 0..BOUNDARY_REPEATS + WARMUP {
        let (round_trip, inject, submissions) =
            injection_round_trip(context, &device_local, state_region, &write, &decay);
        let (mapped_round_trip, _, _) =
            injection_round_trip(context, &mapped, state_region, &write, &decay);
        round_trip_submissions = submissions;
        if repeat >= WARMUP {
            round_trip_us.push(round_trip);
            inject_us.push(inject);
            mapped_round_trip_us.push(mapped_round_trip);
        }
    }

    // ---- The projection. The loop's forward work is `visits / physical`
    // plain forwards. On top of it, a design that injects on the host cuts
    // the graph at the core blocks' starts (there are `depth` of them): it
    // pays one more submission and one round trip per cut. A design that
    // submits every visit on its own -- the one the TODO asked about -- pays
    // a submission per visit; it is projected too, for the comparison.
    let cpu_ms = median(&cpu_decode_us) / 1e3;
    let device_ms = median(&device_decode_us) / 1e3;
    let submit_ms = median(&submit_us) / 1e3;
    let round_trip_ms = median(&round_trip_us) / 1e3;
    let graph_ms = device_ms * visits as f64 / physical as f64;
    let core_blocks = (model.config().plan.depth as f64).max(1.0);
    let cut_ms = graph_ms + core_blocks * (submit_ms + round_trip_ms);
    let per_visit_ms = graph_ms + visits as f64 * submit_ms + core_blocks * round_trip_ms;

    eprintln!(
        "[ace-lm-probe] prefill of {prompt_rows} rows: device plain forward {:.1} ms (after one warm-up)",
        device_prefill_ms
    );
    eprintln!(
        "[ace-lm-probe] decode, us/token: device plain forward ({physical} layers) {} | submissions per forward: {}",
        summary(&device_decode_us),
        summary(&submissions_per_token.iter().map(|&count| count as f64).collect::<Vec<_>>())
    );
    eprintln!(
        "[ace-lm-probe] one submission (begin + submit + fence), us: {}",
        summary(&submit_us)
    );
    eprintln!(
        "[ace-lm-probe] one injection round trip (read back {} KB, inject on the host, upload), us: device-local arena {} ({} submissions) | the host inject alone: {:.1} | mapped arena {}",
        n_embd * 4 / 1024,
        summary(&round_trip_us),
        round_trip_submissions,
        median(&inject_us),
        summary(&mapped_round_trip_us)
    );
    eprintln!(
        "[ace-lm-probe] per token, projected: whole graph {:.1} ms | cut at the {} core-block starts (host inject) {:.1} ms | one submission per visit ({}) {:.1} ms | CPU loop {:.1} ms",
        graph_ms,
        core_blocks as usize,
        cut_ms,
        visits,
        per_visit_ms,
        cpu_ms
    );
}
