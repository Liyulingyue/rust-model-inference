//! Full-sequence Wan2.1-T2V-1.3B diffusion transformer.
use crate::compute::{linear::LinearExecutor, ComputePolicy, UsedBackend};
use crate::core::{tensor::TensorSource, thread_pool::ComputePool};
use crate::ops::nn::{
    attention_on_cpu, checked_len, gelu_inplace, load_float_values, rms_norm_rows, silu_inplace,
    AttentionSpec, Linear,
};
use std::sync::Arc;

const DIM: usize = 1536;
const HEAD_DIM: usize = 128;
const HEADS: usize = DIM / HEAD_DIM;
const FFN: usize = 8960;
const TEXT_ROWS: usize = 512;
const TEXT_DIM: usize = 4096;
const PATCH: usize = 64;
const EPS: f32 = 1e-6;

/// The query tokens one attention submission carries.
///
/// The online attention kernel's workgroup holds forty-eight queries, so
/// the tile decides how many workgroups a submission has: a tile of a
/// hundred and twenty-eight queries is thirty-six workgroups, which the
/// device runs on thirty-six of its multiprocessors while the rest wait,
/// and the attention takes two and a half times longer than it does with a
/// tile that fills the device.
///
/// The device runs ninety-six of them at a time (forty-eight
/// multiprocessors, two blocks each, the kernel's block holding
/// forty-eight queries per head), so a thousand and fifty-six is eleven
/// full waves: the bench measures it at four and a half percent less
/// than the two hundred and fifty-six that fill it once.
const ATTENTION_WORKGROUPS: usize = 1056;
const ATTENTION_QUERIES_PER_WORKGROUP: usize = 48;
const ATTENTION_TILE_TOKENS: usize =
    ATTENTION_WORKGROUPS.div_ceil(HEADS) * ATTENTION_QUERIES_PER_WORKGROUP;

/// The token rows one packed projection call carries.
///
/// The device runs the packed projections faster in bigger batches: the
/// bench measures a Q4_K projection of the Wan's shapes at 1.0 tera MACs
/// per second with a hundred and twenty-eight rows per call, 1.5 with a
/// thousand and twenty-eight and 1.8 with four thousand, and the round
/// trips per call shrink with it.
///
/// The packed kernels give the same numbers for any batch size (the bench
/// compares them bit for bit), so this changes the time and not the
/// video.
const PACKED_PROJECTION_ROWS: usize = 4096;

/// The token rows the F32 projection call carries.
///
/// The F32 projections pick their kernel by the rows the call carries: a
/// call of thirty-two rows or fewer sums the input dimension in a tree, a
/// bigger one sums it in order, and the two sums differ in their last
/// bits. The tile is therefore part of the numbers the model produces,
/// and changing it changes the video -- so the one F32 projection of the
/// DiT (the patch embedding) keeps the batch its numbers were measured
/// with.
const F32_PROJECTION_ROWS: usize = 128;

struct AttentionWeights<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
}

struct Block<'a> {
    attn: AttentionWeights<'a>,
    cross: AttentionWeights<'a>,
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    modulation: Vec<f32>,
    up: Linear<'a>,
    down: Linear<'a>,
}

pub(super) struct Dit<'a> {
    patch: Linear<'a>,
    text: [Linear<'a>; 2],
    time: [Linear<'a>; 2],
    time_proj: Linear<'a>,
    blocks: Vec<Block<'a>>,
    head: Linear<'a>,
    head_modulation: Vec<f32>,
}

fn linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
) -> Result<Linear<'a>, String> {
    Linear::from_source(
        source,
        &format!("dit.{name}.weight"),
        Some(&format!("dit.{name}.bias")),
        input,
        output,
    )
}

fn values(source: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    load_float_values(source, &format!("dit.{name}"), dims)
}

impl<'a> AttentionWeights<'a> {
    fn load(source: &'a dyn TensorSource, prefix: &str) -> Result<Self, String> {
        let projection = |suffix| linear(source, &format!("{prefix}.{suffix}"), DIM, DIM);
        let norm = |suffix| {
            values(
                source,
                &format!("{prefix}.norm_{suffix}.weight"),
                &[DIM as u64],
            )
        };
        Ok(Self {
            q: projection("q")?,
            k: projection("k")?,
            v: projection("v")?,
            o: projection("o")?,
            norm_q: norm("q")?,
            norm_k: norm("k")?,
        })
    }
}

impl<'a> Dit<'a> {
    pub(super) fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let mut blocks = Vec::with_capacity(30);
        for i in 0..30 {
            let prefix = format!("blocks.{i}");
            blocks.push(Block {
                attn: AttentionWeights::load(source, &format!("{prefix}.self_attn"))?,
                cross: AttentionWeights::load(source, &format!("{prefix}.cross_attn"))?,
                norm_weight: values(source, &format!("{prefix}.norm3.weight"), &[DIM as u64])?,
                norm_bias: values(source, &format!("{prefix}.norm3.bias"), &[DIM as u64])?,
                modulation: values(source, &format!("{prefix}.modulation"), &[DIM as u64, 6, 1])?,
                up: linear(source, &format!("{prefix}.ffn.0"), DIM, FFN)?,
                down: linear(source, &format!("{prefix}.ffn.2"), FFN, DIM)?,
            });
        }
        Ok(Self {
            patch: linear(source, "patch_embedding", PATCH, DIM)?,
            text: [
                linear(source, "text_embedding.0", TEXT_DIM, DIM)?,
                linear(source, "text_embedding.2", DIM, DIM)?,
            ],
            time: [
                linear(source, "time_embedding.0", 256, DIM)?,
                linear(source, "time_embedding.2", DIM, DIM)?,
            ],
            time_proj: linear(source, "time_projection.1", DIM, 6 * DIM)?,
            blocks,
            head: linear(source, "head.head", DIM, PATCH)?,
            head_modulation: values(source, "head.modulation", &[DIM as u64, 2, 1])?,
        })
    }

    pub(super) fn prepare<'m>(
        &'m self,
        shape: [usize; 4],
        contexts: [&[f32]; 2],
        policy: ComputePolicy,
        pool: &Arc<ComputePool>,
    ) -> Result<Run<'m, 'a>, String> {
        let grid = grid(shape)?;
        let tokens = checked_len("Wan DiT grid", &grid)?;
        let mut bindings = vec![
            &self.text[0],
            &self.text[1],
            &self.time[0],
            &self.time[1],
            &self.time_proj,
        ];
        for block in &self.blocks {
            for a in [&block.attn, &block.cross] {
                bindings.extend([&a.q, &a.k, &a.v, &a.o]);
            }
            bindings.extend([&block.up, &block.down]);
        }
        let mut executor = LinearExecutor::new(
            policy,
            bindings
                .into_iter()
                .map(Linear::weight_only_binding)
                .collect(),
            PACKED_PROJECTION_ROWS,
            Arc::clone(pool),
        )
        .map_err(|e| e.to_string())?;
        // Two projections keep the small batches: the patch embedding,
        // because it is F32 and its numbers depend on the rows its call
        // carries (see `F32_PROJECTION_ROWS`), and the head, because its
        // output is so narrow (sixty-four columns) that a call of more
        // than a hundred and twenty-eight rows would be big enough for
        // the device -- and the device's sum and the host's are not the
        // same number.
        let mut small_executor = LinearExecutor::new(
            policy,
            vec![
                Linear::weight_only_binding(&self.patch),
                Linear::weight_only_binding(&self.head),
            ],
            F32_PROJECTION_ROWS,
            Arc::clone(pool),
        )
        .map_err(|e| e.to_string())?;
        let mut keys_values = [Vec::new(), Vec::new()];
        for (context, layers) in contexts.into_iter().zip(&mut keys_values) {
            if context.len() != TEXT_ROWS * TEXT_DIM {
                return Err("Wan DiT requires a 512 by 4096 context".into());
            }
            let used = context_projection_rows(context, TEXT_DIM);
            let mut hidden = [Vec::new()];
            project(
                &mut executor,
                [&self.text[0]],
                &context[..used * TEXT_DIM],
                &mut hidden,
            )?;
            gelu_inplace(&mut hidden[0]);
            let mut projected = [Vec::new()];
            project(&mut executor, [&self.text[1]], &hidden[0], &mut projected)?;
            for b in &self.blocks {
                let mut kv = [Vec::new(), Vec::new()];
                project(
                    &mut executor,
                    [&b.cross.k, &b.cross.v],
                    &projected[0],
                    &mut kv,
                )?;
                let [k, mut v] = kv;
                let mut k = rms_norm_rows(&k, used, &b.cross.norm_k, EPS)?;
                restore_context_rows(&mut k, DIM);
                restore_context_rows(&mut v, DIM);
                layers.push([k, v]);
            }
        }
        // This switch affects the entire executor for the rest of its lifetime.
        // Keep it last, after the text MLP and BOTH branches' cached K/V.
        // Rebuilding the cache must use a fresh executor to preserve those sums.
        #[cfg(feature = "vulkan")]
        executor.enable_tiled_weight_only(tokens);
        // The small executor needs the same switch: the head projection is a
        // packed one, and the device runs a packed projection through the
        // tiled kernel only after the switch is on. Without it the head
        // takes the ordinary weight-only kernel and sums its row in a
        // different order, which changes the video.
        #[cfg(feature = "vulkan")]
        small_executor.enable_tiled_weight_only(tokens);
        Ok(Run {
            dit: self,
            executor,
            small_executor,
            attention: Attention::new(policy, tokens, Arc::clone(pool))?,
            keys_values,
            shape,
            rotation: Rotation::new(grid),
            tokens,
            pool: Arc::clone(pool),
            buffers: Buffers::default(),
        })
    }
}

fn context_projection_rows(context: &[f32], width: usize) -> usize {
    // Keep the first zero row after the last real token (index + 2 rows).
    // It picks up learned biases in the text MLP and K/V projections.
    context
        .chunks_exact(width)
        .rposition(|row| row.iter().any(|&x| x != 0.0))
        .map_or(1, |i| (i + 2).min(TEXT_ROWS))
}

fn restore_context_rows(rows: &mut Vec<f32>, width: usize) {
    // Cross-attention is unmasked. Every copy participates in the softmax.
    let used = rows.len() / width;
    let last = rows.len() - width..rows.len();
    rows.reserve((TEXT_ROWS - used) * width);
    for _ in used..TEXT_ROWS {
        rows.extend_from_within(last.clone());
    }
}

/// The projection's output buffers, kept between the calls.
///
/// A step writes tens of gigabytes through these buffers. A buffer that
/// is thrown away gives its pages back to the system, and the next one
/// faults them in again, one page at a time, so the buffers are kept and
/// written again.
#[derive(Default)]
struct Buffers {
    /// The self attention's queries, keys and values.
    qkv: [Vec<f32>; 3],
    /// The self attention's normalized queries and keys.
    normed: [Vec<f32>; 2],
    /// The cross attention's normalized input.
    cross_norm: [Vec<f32>; 1],
    /// The self attention's output projection.
    update: [Vec<f32>; 1],
    /// The cross attention's query.
    cross_q: [Vec<f32>; 1],
    /// The cross attention's normalized query.
    cross_q_norm: [Vec<f32>; 1],
    /// The cross attention's output projection.
    cross_update: [Vec<f32>; 1],
    /// The feed-forward layer's intermediate.
    hidden: [Vec<f32>; 1],
    /// The feed-forward layer's output projection.
    hidden_update: [Vec<f32>; 1],
    /// The prediction head.
    head: [Vec<f32>; 1],
    /// The modulated norm of the self attention's input.
    mod_norm: [Vec<f32>; 1],
    /// The modulated norm of the feed-forward layer's input.
    ffn_norm: [Vec<f32>; 1],
    /// The modulated norm of the prediction head's input.
    head_norm: [Vec<f32>; 1],
}

pub(super) fn project<'a, const N: usize>(
    executor: &mut LinearExecutor<'_, 'a>,
    weights: [&Linear<'a>; N],
    input: &[f32],
    outputs: &mut [Vec<f32>; N],
) -> Result<(), String> {
    if std::env::var_os("RMI_WAN_PROJECT_PROFILE").is_none() {
        return project_inner(executor, weights, input, outputs);
    }
    let started = std::time::Instant::now();
    let result = project_inner(executor, weights, input, outputs);
    profile_add(
        weights[0].n_in(),
        weights[0].n_out(),
        input.len() / weights[0].n_in(),
        started.elapsed().as_nanos() as u64,
    );
    result
}

/// The time every projection takes, by its shape.
///
/// The projections are the second largest cost of a denoising step, and their
/// shapes differ a lot: the query, key and value projection is wide and
/// narrow, the feed-forward one is wide and wide. The split is worth a
/// number of its own.
pub(crate) static PROJECT_PROFILE: std::sync::Mutex<
    std::collections::BTreeMap<(usize, usize), (u64, u64, u64)>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The time of one projection, by its shape.
pub(crate) fn profile_add(n_in: usize, n_out: usize, rows: usize, nanos: u64) {
    let mut guard = PROJECT_PROFILE
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let entry = guard.entry((n_in, n_out)).or_insert((0, 0, 0));
    entry.0 += nanos;
    entry.1 += rows as u64;
    entry.2 += 1;
}

/// Print the projections' time, the slowest shape first.
pub(crate) fn profile_dump() {
    let mut guard = PROJECT_PROFILE
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let map = std::mem::take(&mut *guard);
    let mut rows: Vec<_> = map.into_iter().collect();
    rows.sort_by_key(|(_, (nanos, _, _))| std::cmp::Reverse(*nanos));
    for ((n_in, n_out), (nanos, total_rows, calls)) in rows {
        eprintln!(
            "[PROJECT] {n_in}x{n_out}: {:.2}s  rows={total_rows} calls={calls}",
            nanos as f64 / 1e9
        );
    }
}

fn project_inner<'a, const N: usize>(
    executor: &mut LinearExecutor<'_, 'a>,
    weights: [&Linear<'a>; N],
    input: &[f32],
    outputs: &mut [Vec<f32>; N],
) -> Result<(), String> {
    let width = weights[0].n_in();
    let rows = input.len() / width;
    for (index, linear) in weights.iter().enumerate() {
        let len = rows * linear.n_out();
        if outputs[index].len() < len {
            outputs[index].resize(len, 0.0);
        } else {
            outputs[index].truncate(len);
        }
    }
    let tile = width * executor.max_rows();
    if input.len() <= tile {
        let slices = outputs.each_mut().map(|output| output.as_mut_slice());
        return Linear::forward_group_into(weights, executor, input, rows, slices);
    }
    let mut offset = 0usize;
    for part in input.chunks(tile) {
        let part_rows = part.len() / width;
        // Every output holds `rows` rows of its own width, so the chunk's
        // rows are the same range in every one of them.
        let slices = outputs.each_mut().map(|output| {
            let n_out = output.len() / rows;
            &mut output[offset * n_out..(offset + part_rows) * n_out]
        });
        Linear::forward_group_into(weights, executor, part, part_rows, slices)?;
        offset += part_rows;
    }
    Ok(())
}

fn grid([c, f, h, w]: [usize; 4]) -> Result<[usize; 3], String> {
    if c != 16
        || f == 0
        || h < 2
        || w < 2
        || h % 2 != 0
        || w % 2 != 0
        || [f, h / 2, w / 2].into_iter().any(|axis| axis > 1024)
    {
        return Err("Wan DiT requires 16 channels, positive frames, even spatial dimensions and at most 1024 patches per axis".into());
    }
    Ok([f, h / 2, w / 2])
}

// Convolution flattens [channel, dy, dx]; the prediction head flattens [dy, dx, channel].
fn patch_indices(shape: [usize; 4], mut visit: impl FnMut(usize, usize, usize)) {
    let [channels, frames, h, w] = shape;
    for f in 0..frames {
        for y in 0..h {
            for x in 0..w {
                let token = (f * (h / 2) + y / 2) * (w / 2) + x / 2;
                let pixel = (y % 2) * 2 + x % 2;
                for c in 0..channels {
                    visit(
                        ((c * frames + f) * h + y) * w + x,
                        token * PATCH + c * 4 + pixel,
                        token * PATCH + pixel * channels + c,
                    );
                }
            }
        }
    }
}

struct Rotation {
    grid: [usize; 3],
    axes: [Vec<(f64, f64)>; 3],
}

impl Rotation {
    // 64 complex pairs per head, split into independent time/height/width bases.
    const PAIRS: [usize; 3] = [22, 21, 21];
    fn new(grid: [usize; 3]) -> Self {
        let axes = std::array::from_fn(|axis| {
            let n = Self::PAIRS[axis];
            (0..grid[axis])
                .flat_map(|pos| {
                    (0..n).map(move |i| {
                        (pos as f64 * 10000f64.powf(-(i as f64) / n as f64)).sin_cos()
                    })
                })
                .collect()
        });
        Self { grid, axes }
    }
    /// The rotation, over the pool's threads.
    ///
    /// The rows do not see each other, so the pool's threads take a row
    /// each, and every row gets the numbers the single-threaded walk gives
    /// it.
    /// The rotation of one row.
    fn apply_row(&self, token: usize, row: &mut [f32]) {
        let [_, h, w] = self.grid;
        let positions = [token / (h * w), token / w % h, token % w];
        for head in row.chunks_exact_mut(HEAD_DIM) {
            let mut pairs = head.chunks_exact_mut(2);
            for (axis, pos) in positions.iter().enumerate() {
                let n = Self::PAIRS[axis];
                for &(sin, cos) in &self.axes[axis][pos * n..(pos + 1) * n] {
                    let pair = pairs.next().unwrap();
                    let (a, b) = (pair[0] as f64, pair[1] as f64);
                    pair[0] = (a * cos - b * sin) as f32;
                    pair[1] = (a * sin + b * cos) as f32;
                }
            }
        }
    }

    fn apply(&self, data: &mut [f32]) {
        for (token, row) in data.chunks_exact_mut(DIM).enumerate() {
            self.apply_row(token, row);
        }
    }

    /// The rotation, over the pool's threads.
    ///
    /// The rows do not see each other, so the pool's threads take a row
    /// each, and every row gets the numbers the single-threaded walk gives
    /// it.
    fn apply_parallel(&self, pool: &ComputePool, data: &mut [f32]) {
        let rows = data.len() / DIM;
        if pool.is_dispatching_here() || pool.n_threads() <= 1 || rows < 2 {
            self.apply(data);
            return;
        }
        let data_ptr = data.as_mut_ptr();
        pool.compute(|worker, threads| {
            let per = rows.div_ceil(threads);
            for token in worker * per..((worker + 1) * per).min(rows) {
                // Each worker owns the rows it walks for the duration of
                // the dispatch.
                let row = unsafe { std::slice::from_raw_parts_mut(data_ptr.add(token * DIM), DIM) };
                self.apply_row(token, row);
            }
        });
    }
}

pub(crate) static PROF_MOD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static PROF_NORM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static PROF_ROPE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static PROF_GATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static PROF_LN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn prof_add(slot: &std::sync::atomic::AtomicU64, nanos: u64) {
    if !step_time::enabled() {
        return;
    }
    slot.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
}

struct Attention {
    pool: Arc<ComputePool>,
    policy: ComputePolicy,
    #[cfg(feature = "vulkan")]
    device: Option<crate::vulkan::ops::AttentionRuntime>,
}

impl Attention {
    fn new(policy: ComputePolicy, _tokens: usize, pool: Arc<ComputePool>) -> Result<Self, String> {
        #[cfg(feature = "vulkan")]
        let device = match policy.context().map_err(|e| e.to_string())? {
            Some(ctx) => match crate::vulkan::ops::AttentionRuntime::new(
                ctx,
                (
                    _tokens.min(ATTENTION_TILE_TOKENS) * DIM,
                    _tokens.max(TEXT_ROWS) * DIM,
                ),
            ) {
                Ok(dev) => Some(dev),
                Err(e) if policy == ComputePolicy::Vulkan => return Err(e.to_string()),
                Err(e) => {
                    log::info!("Wan DiT attention falling back to CPU: {e}");
                    None
                }
            },
            None => None,
        };
        Ok(Self {
            pool,
            policy,
            #[cfg(feature = "vulkan")]
            device,
        })
    }

    fn forward(&mut self, q: &[f32], k: &[f32], v: &[f32]) -> Result<Vec<f32>, String> {
        let spec = AttentionSpec {
            query_tokens: q.len() / DIM,
            key_tokens: k.len() / DIM,
            query_heads: HEADS,
            key_value_heads: HEADS,
            head_dim: HEAD_DIM,
            scale: (HEAD_DIM as f32).sqrt().recip(),
            causal: false,
        };
        #[cfg(feature = "vulkan")]
        if let Some(dev) = &mut self.device {
            let mut output = vec![0.; q.len()];
            let result = dev
                .forward_noncausal_tiled_f16_query(q, k, v, &mut output, spec)
                .map_err(|e| e.to_string())
                .and_then(|_| {
                    // The output holds millions of values and the check
                    // walks the key history of three rows: both are the
                    // host's work while the device waits, so both go over
                    // the pool's threads.
                    let ok = crate::ops::float::all_finite_parallel(&self.pool, &output)
                        && crate::ops::nn::attention_matches_cpu_sampled_with_limit_and_pool(
                            &self.pool,
                            q,
                            k,
                            v,
                            &output,
                            spec,
                            &[0, spec.query_tokens / 2, spec.query_tokens - 1],
                            // The device kernel rounds the queries to F16, so
                            // its difference from the host's is about 1e-4 of
                            // the scale, where the ordinary limit is about
                            // 1e-5 of it.
                            8.0,
                        );
                    if ok {
                        Ok(())
                    } else {
                        Err("Wan Vulkan attention differs from CPU sample".into())
                    }
                });
            match result {
                Ok(()) => {
                    self.policy
                        .trace("wan_dit_attention", UsedBackend::Vulkan, spec.query_tokens);
                    return Ok(output);
                }
                Err(e) if self.policy == ComputePolicy::Vulkan => return Err(e),
                Err(e) => {
                    log::info!("Wan DiT attention falling back to CPU: {e}");
                    self.device = None;
                }
            }
        }
        self.policy
            .trace("wan_dit_attention", UsedBackend::Cpu, spec.query_tokens);
        let workers = self.pool.n_threads().min(spec.query_tokens);
        if workers == 1 {
            return attention_on_cpu(q, k, v, spec);
        }
        let parts: Vec<_> = (0..workers).map(|_| std::sync::OnceLock::new()).collect();
        self.pool.compute(|worker, _| {
            if worker >= workers {
                return;
            }
            let first = worker * spec.query_tokens / workers;
            let end = (worker + 1) * spec.query_tokens / workers;
            parts[worker].get_or_init(|| {
                attention_on_cpu(
                    &q[first * DIM..end * DIM],
                    k,
                    v,
                    AttentionSpec {
                        query_tokens: end - first,
                        ..spec
                    },
                )
            });
        });
        let mut output = Vec::with_capacity(q.len());
        for part in parts {
            output.extend(
                part.into_inner()
                    .ok_or("Wan DiT attention worker did not finish")??,
            );
        }
        Ok(output)
    }
}

fn timestep_embedding(t: u32) -> [f32; 256] {
    let mut e = [0.; 256];
    for i in 0..128 {
        let (sin, cos) = (t as f64 * 10000f64.powf(-(i as f64) / 128.)).sin_cos();
        e[i] = cos as f32;
        e[i + 128] = sin as f32;
    }
    e
}

/// The modulated norm of the input, into a buffer the caller owns.
///
/// The layer norm and the modulation are both row-wise, so the pool's
/// threads take a row each, and every row gets the numbers the
/// single-threaded walk gives it. The buffer is kept between the calls, so
/// the norm does not allocate and zero a tensor of its own every time.
fn modulated_into(
    pool: &ComputePool,
    x: &[f32],
    shift: &[f32],
    scale: &[f32],
    norm: &mut Vec<f32>,
) -> Result<(), String> {
    const UNIT: [f32; DIM] = [1.; DIM];
    let rows = x.len() / DIM;
    if norm.len() < x.len() {
        norm.resize(x.len(), 0.0);
    } else {
        norm.truncate(x.len());
    }
    crate::ops::nn::layer_norm_rows_into_parallel(pool, x, rows, Some(&UNIT), None, EPS, norm)?;
    let norm_ptr = norm.as_mut_ptr();
    pool.compute(|worker, threads| {
        let per = rows.div_ceil(threads);
        for row_index in worker * per..((worker + 1) * per).min(rows) {
            // Each worker owns the rows it walks for the duration of the
            // dispatch.
            let row = unsafe { std::slice::from_raw_parts_mut(norm_ptr.add(row_index * DIM), DIM) };
            for c in 0..DIM {
                row[c] = row[c] * (1. + scale[c]) + shift[c];
            }
        }
    });
    Ok(())
}

/// The residual add of the cross attention, over the pool's threads.
///
/// The rows do not see each other, so the pool's threads take a row each,
/// and every row gets the numbers the single-threaded walk gives it.
fn add_rows_parallel(pool: &ComputePool, x: &mut [f32], delta: &[f32]) {
    let rows = x.len() / DIM;
    if pool.is_dispatching_here() || pool.n_threads() <= 1 || rows < 2 {
        for (xi, d) in x.iter_mut().zip(delta) {
            *xi += d;
        }
        return;
    }
    let x_ptr = x.as_mut_ptr();
    pool.compute(|worker, threads| {
        let per = rows.div_ceil(threads);
        for row_index in worker * per..((worker + 1) * per).min(rows) {
            // Each worker owns the rows it walks for the duration of the
            // dispatch.
            let row = unsafe { std::slice::from_raw_parts_mut(x_ptr.add(row_index * DIM), DIM) };
            let d = &delta[row_index * DIM..(row_index + 1) * DIM];
            for c in 0..DIM {
                row[c] += d[c];
            }
        }
    });
}

/// The GELU of the feed-forward layer, over the pool's threads.
///
/// The activation is element-wise, so the threads split the values and
/// every element keeps the number the single-threaded kernel gives it: the
/// same tanh, the same order, the same bits. On the default canvas the
/// feed-forward layer's intermediate is five billion elements, and one
/// thread spends longer on them than the device spends on the whole
/// projection.
fn gelu_inplace_parallel(pool: &ComputePool, values: &mut [f32]) {
    let workers = pool.n_threads();
    if workers <= 1 || values.len() < 1 << 16 {
        gelu_inplace(values);
        return;
    }
    let chunk = values.len().div_ceil(workers);
    let base = values.as_mut_ptr();
    let len = values.len();
    pool.compute(|worker, _| {
        if worker >= workers {
            return;
        }
        let start = worker * chunk;
        let end = (start + chunk).min(len);
        if start < end {
            // SAFETY: the workers write to disjoint ranges of one slice, so
            // no two of them touch the same element.
            let part = unsafe { std::slice::from_raw_parts_mut(base.add(start), end - start) };
            gelu_inplace(part);
        }
    });
}

/// The gated add, over the pool's threads.
///
/// The rows do not see each other, so the pool's threads take a row each,
/// and every row gets the numbers the single-threaded walk gives it.
fn gated_add(pool: &ComputePool, x: &mut [f32], update: &[f32], gate: &[f32]) {
    let rows = x.len() / DIM;
    if pool.is_dispatching_here() || pool.n_threads() <= 1 || rows < 2 {
        for (row, y) in x.chunks_exact_mut(DIM).zip(update.chunks_exact(DIM)) {
            for c in 0..DIM {
                row[c] += y[c] * gate[c];
            }
        }
        return;
    }
    let x_ptr = x.as_mut_ptr();
    pool.compute(|worker, threads| {
        let per = rows.div_ceil(threads);
        for row_index in worker * per..((worker + 1) * per).min(rows) {
            // Each worker owns the rows it walks for the duration of the
            // dispatch.
            let row = unsafe { std::slice::from_raw_parts_mut(x_ptr.add(row_index * DIM), DIM) };
            let y = &update[row_index * DIM..(row_index + 1) * DIM];
            for c in 0..DIM {
                row[c] += y[c] * gate[c];
            }
        }
    });
}

/// The row-wise root mean square normalization, into a buffer the caller owns.
///
/// The buffer is kept between the calls, so it is only given the room it
/// needs when it grows.
fn rms_norm_rows_into(
    pool: &ComputePool,
    input: &[f32],
    rows: usize,
    weight: &[f32],
    output: &mut Vec<f32>,
) -> Result<(), String> {
    if output.len() < input.len() {
        output.resize(input.len(), 0.0);
    } else {
        output.truncate(input.len());
    }
    crate::ops::nn::rms_norm_rows_into_parallel(pool, input, rows, weight, EPS, output)
}

/// The row-wise layer normalization, into a buffer the caller owns.
///
/// The buffer is kept between the calls, so it is only given the room it
/// needs when it grows.
fn layer_norm_rows_into(
    pool: &ComputePool,
    input: &[f32],
    rows: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    epsilon: f32,
    output: &mut Vec<f32>,
) -> Result<(), String> {
    if output.len() < input.len() {
        output.resize(input.len(), 0.0);
    } else {
        output.truncate(input.len());
    }
    crate::ops::nn::layer_norm_rows_into_parallel(pool, input, rows, weight, bias, epsilon, output)
}

impl<'a> Block<'a> {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ex: &mut LinearExecutor<'_, 'a>,
        attn: &mut Attention,
        rot: &Rotation,
        kv: &[Vec<f32>; 2],
        time: &[f32],
        x: &mut [f32],
        pool: &ComputePool,
        buffers: &mut Buffers,
    ) -> Result<(), String> {
        let e: Vec<_> = self
            .modulation
            .iter()
            .zip(time)
            .map(|(a, b)| a + b)
            .collect();
        let part = |i: usize| &e[i * DIM..(i + 1) * DIM];
        let rows = x.len() / DIM;
        {
            let t = std::time::Instant::now();
            modulated_into(pool, x, part(0), part(1), &mut buffers.mod_norm[0])?;
            let norm = &buffers.mod_norm[0];
            prof_add(&PROF_MOD, t.elapsed().as_nanos() as u64);
            let a = &self.attn;
            let started = step_time::enabled().then(std::time::Instant::now);
            project(ex, [&a.q, &a.k, &a.v], &norm, &mut buffers.qkv)?;
            let t = std::time::Instant::now();
            rms_norm_rows_into(
                pool,
                &buffers.qkv[0],
                rows,
                &a.norm_q,
                &mut buffers.normed[0],
            )?;
            rms_norm_rows_into(
                pool,
                &buffers.qkv[1],
                rows,
                &a.norm_k,
                &mut buffers.normed[1],
            )?;
            prof_add(&PROF_NORM, t.elapsed().as_nanos() as u64);
            let t = std::time::Instant::now();
            rot.apply_parallel(pool, &mut buffers.normed[0]);
            rot.apply_parallel(pool, &mut buffers.normed[1]);
            prof_add(&PROF_ROPE, t.elapsed().as_nanos() as u64);
            if let Some(started) = started {
                step_time::add(&step_time::PROJECT, started.elapsed().as_nanos() as u64);
            }
            let attention = step_time::enabled().then(std::time::Instant::now);
            let result = attn.forward(&buffers.normed[0], &buffers.normed[1], &buffers.qkv[2])?;
            if let Some(attention) = attention {
                step_time::add(&step_time::SELF_ATTN, attention.elapsed().as_nanos() as u64);
            }
            let started = step_time::enabled().then(std::time::Instant::now);
            project(ex, [&a.o], &result, &mut buffers.update)?;
            if let Some(started) = started {
                step_time::add(&step_time::PROJECT, started.elapsed().as_nanos() as u64);
            }
            let started = step_time::enabled().then(std::time::Instant::now);
            gated_add(pool, x, &buffers.update[0], part(2));
            prof_add(
                &PROF_GATE,
                started.map(|s| s.elapsed().as_nanos() as u64).unwrap_or(0),
            );
            if let Some(started) = started {
                step_time::add(&step_time::HOST_SIDE, started.elapsed().as_nanos() as u64);
            }
        }
        {
            let t = std::time::Instant::now();
            layer_norm_rows_into(
                pool,
                x,
                rows,
                Some(&self.norm_weight),
                Some(&self.norm_bias),
                EPS,
                &mut buffers.cross_norm[0],
            )?;
            prof_add(&PROF_LN, t.elapsed().as_nanos() as u64);
            let norm = &buffers.cross_norm[0];
            let a = &self.cross;
            let started = step_time::enabled().then(std::time::Instant::now);
            project(ex, [&a.q], norm, &mut buffers.cross_q)?;
            rms_norm_rows_into(
                pool,
                &buffers.cross_q[0],
                rows,
                &a.norm_q,
                &mut buffers.cross_q_norm[0],
            )?;
            if let Some(started) = started {
                step_time::add(&step_time::PROJECT, started.elapsed().as_nanos() as u64);
            }
            let attention = step_time::enabled().then(std::time::Instant::now);
            let result = attn.forward(&buffers.cross_q_norm[0], &kv[0], &kv[1])?;
            if let Some(attention) = attention {
                step_time::add(
                    &step_time::CROSS_ATTN,
                    attention.elapsed().as_nanos() as u64,
                );
            }
            let started = step_time::enabled().then(std::time::Instant::now);
            project(ex, [&a.o], &result, &mut buffers.cross_update)?;
            if let Some(started) = started {
                step_time::add(&step_time::PROJECT, started.elapsed().as_nanos() as u64);
            }
            let started = step_time::enabled().then(std::time::Instant::now);
            add_rows_parallel(pool, x, &buffers.cross_update[0]);
            if let Some(started) = started {
                step_time::add(&step_time::HOST_SIDE, started.elapsed().as_nanos() as u64);
            }
        }
        // The feed-forward layer is token-local; bound its 8960-wide intermediate.
        for tile in x.chunks_mut(ex.max_rows() * DIM) {
            let t = std::time::Instant::now();
            modulated_into(pool, tile, part(3), part(4), &mut buffers.ffn_norm[0])?;
            let norm = &buffers.ffn_norm[0];
            prof_add(&PROF_MOD, t.elapsed().as_nanos() as u64);
            let started = step_time::enabled().then(std::time::Instant::now);
            // The layer's intermediate stays on the device when the device
            // can hold it: the wide tensor never comes back to the host.
            let rows = tile.len() / DIM;
            let want = rows * DIM;
            if buffers.hidden_update[0].len() < want {
                buffers.hidden_update[0].resize(want, 0.0);
            } else {
                buffers.hidden_update[0].truncate(want);
            }
            let device = Linear::feed_forward(
                ex,
                &self.up,
                &self.down,
                &norm,
                rows,
                &mut buffers.hidden_update[0],
            )?;
            if !device {
                // Each part is timed on its own, so the split adds up to the
                // layer's time.
                let up_started = step_time::enabled().then(std::time::Instant::now);
                project(ex, [&self.up], &norm, &mut buffers.hidden)?;
                if let Some(started) = up_started {
                    step_time::add(&step_time::PROJECT, started.elapsed().as_nanos() as u64);
                }
                let gelu_started = step_time::enabled().then(std::time::Instant::now);
                gelu_inplace_parallel(pool, &mut buffers.hidden[0]);
                if let Some(started) = gelu_started {
                    step_time::add(&step_time::GELU, started.elapsed().as_nanos() as u64);
                }
                let down_started = step_time::enabled().then(std::time::Instant::now);
                project(
                    ex,
                    [&self.down],
                    &buffers.hidden[0],
                    &mut buffers.hidden_update,
                )?;
                if let Some(started) = down_started {
                    step_time::add(&step_time::PROJECT, started.elapsed().as_nanos() as u64);
                }
            } else if let Some(started) = started {
                step_time::add(&step_time::PROJECT, started.elapsed().as_nanos() as u64);
            }
            let started = step_time::enabled().then(std::time::Instant::now);
            gated_add(pool, tile, &buffers.hidden_update[0], part(5));
            if let Some(started) = started {
                step_time::add(&step_time::HOST_SIDE, started.elapsed().as_nanos() as u64);
            }
        }
        if step_time::enabled() {
            step_time::BLOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }
}

/// Where a DiT step goes, measured on request.
///
/// The device side of a step is one number in the wall clock, so the
/// split is worth having: `RMI_WAN_STEP_TIME=1` prints the attention,
/// the projections and the host side of every step.
pub(crate) mod step_time {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub static SELF_ATTN: AtomicU64 = AtomicU64::new(0);
    pub static CROSS_ATTN: AtomicU64 = AtomicU64::new(0);
    pub static PROJECT: AtomicU64 = AtomicU64::new(0);
    pub static HOST_SIDE: AtomicU64 = AtomicU64::new(0);
    pub static GELU: AtomicU64 = AtomicU64::new(0);
    pub static BLOCKS: AtomicU64 = AtomicU64::new(0);

    /// Whether the split is asked for.
    pub fn enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("RMI_WAN_STEP_TIME").is_some())
    }

    pub fn add(bucket: &AtomicU64, nanos: u64) {
        bucket.fetch_add(nanos, Ordering::Relaxed);
    }

    /// Print the split of the steps that ran since the last call.
    pub fn dump(step: usize) {
        if !enabled() {
            return;
        }
        let seconds = |bucket: &AtomicU64| bucket.swap(0, Ordering::Relaxed) as f64 / 1e9;
        eprintln!(
            "[WAN-STEP-TIME] step={step} blocks={} self_attention={:.2}s cross_attention={:.2}s \
             projections={:.2}s host_side={:.2}s gelu={:.2}s",
            BLOCKS.swap(0, Ordering::Relaxed),
            seconds(&SELF_ATTN),
            seconds(&CROSS_ATTN),
            seconds(&PROJECT),
            seconds(&HOST_SIDE),
            seconds(&GELU),
        );
    }
}

pub(super) struct Run<'m, 'a> {
    dit: &'m Dit<'a>,
    executor: LinearExecutor<'m, 'a>,
    small_executor: LinearExecutor<'m, 'a>,
    attention: Attention,
    keys_values: [Vec<[Vec<f32>; 2]>; 2],
    shape: [usize; 4],
    rotation: Rotation,
    tokens: usize,
    pool: Arc<ComputePool>,
    buffers: Buffers,
}

impl Run<'_, '_> {
    pub(super) fn predict(
        &mut self,
        latent: &[f32],
        step: usize,
        timestep: u32,
        guidance: f32,
    ) -> Result<Vec<f32>, String> {
        if latent.len() != checked_len("Wan DiT latent", &self.shape)? || !guidance.is_finite() {
            return Err("Invalid Wan DiT latent or guidance".into());
        }
        let mut patches = vec![0.; latent.len()];
        patch_indices(self.shape, |index, input, _| patches[input] = latent[index]);
        let ex = &mut self.executor;
        let mut patch_buffer = [Vec::new()];
        project(
            &mut self.small_executor,
            [&self.dit.patch],
            &patches,
            &mut patch_buffer,
        )?;
        let patches = &patch_buffer[0];
        // The integer model timestep can repeat while sigma keeps decreasing.
        let prefix = format!("dit_s{step}_t{timestep}");
        super::trace(&format!("{prefix}_patch"), &[self.tokens, DIM], patches)?;
        let mut time_emb = [Vec::new()];
        project(
            ex,
            [&self.dit.time[0]],
            &timestep_embedding(timestep),
            &mut time_emb,
        )?;
        silu_inplace(&mut time_emb[0]);
        let mut time_hidden = [Vec::new()];
        project(ex, [&self.dit.time[1]], &time_emb[0], &mut time_hidden)?;
        let mut shift_scale = self.dit.head_modulation.clone();
        for row in shift_scale.chunks_exact_mut(DIM) {
            for (v, t) in row.iter_mut().zip(&time_hidden[0]) {
                *v += t;
            }
        }
        silu_inplace(&mut time_hidden[0]);
        let mut time_proj = [Vec::new()];
        project(ex, [&self.dit.time_proj], &time_hidden[0], &mut time_proj)?;
        let time = &time_proj[0];
        let mut flows = [Vec::new(), Vec::new()];
        let mut x = Vec::new();
        for (b, flow) in flows.iter_mut().enumerate() {
            let branch = if b == 0 { "cond" } else { "uncond" };
            x.clear();
            x.extend_from_slice(patches);
            for (i, block) in self.dit.blocks.iter().enumerate() {
                block.forward(
                    ex,
                    &mut self.attention,
                    &self.rotation,
                    &self.keys_values[b][i],
                    time,
                    &mut x,
                    &self.pool,
                    &mut self.buffers,
                )?;
                if i == 0 || i == 29 {
                    super::trace(
                        &format!("{prefix}_{branch}_block{i}"),
                        &[self.tokens, DIM],
                        &x,
                    )?;
                }
            }
            modulated_into(
                &self.pool,
                &x,
                &shift_scale[..DIM],
                &shift_scale[DIM..],
                &mut self.buffers.head_norm[0],
            )?;
            project(
                &mut self.small_executor,
                [&self.dit.head],
                &self.buffers.head_norm[0],
                &mut self.buffers.head,
            )?;
            flow.resize(latent.len(), 0.);
            let output = &self.buffers.head[0];
            patch_indices(self.shape, |idx, _, out| flow[idx] = output[out]);
            super::trace(&format!("{prefix}_{branch}_flow"), &self.shape, flow)?;
        }
        let [cond, mut uncond] = flows;
        for (u, c) in uncond.iter_mut().zip(cond) {
            *u += guidance * (c - *u);
        }
        Ok(uncond)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn biased_context_projection_preserves_every_padding_row() {
        let project_rows = |input: &[f32]| {
            input
                .chunks_exact(2)
                .flat_map(|r| [2.0 * r[0] + r[1] + 3.0, r[0] - r[1] - 5.0])
                .collect::<Vec<_>>()
        };
        for real in [0, 1, 17, TEXT_ROWS - 1, TEXT_ROWS] {
            let mut context = vec![0.0; TEXT_ROWS * 2];
            for (i, row) in context[..real * 2].chunks_exact_mut(2).enumerate() {
                if i != 3 {
                    // An interior zero row must not end the prompt.
                    row.copy_from_slice(&[i as f32 + 1.0, 2.0]);
                }
            }
            let used = context_projection_rows(&context, 2);
            assert_eq!(used, (real + 1).min(TEXT_ROWS));
            let mut projected = project_rows(&context[..used * 2]);
            restore_context_rows(&mut projected, 2);
            assert_eq!(projected, project_rows(&context));
        }
    }

    #[test]
    fn patch_and_head_have_distinct_channel_orders() {
        let mut mappings = Vec::new();
        patch_indices([16, 2, 4, 6], |i, p, o| mappings.push((i, p, o)));
        assert!(mappings.contains(&(24, 6 * PATCH, 6 * PATCH)));
        assert!(mappings.contains(&(48 + 7, 7, 49)));
        for col in 0..3 {
            let mut sequence: Vec<_> = mappings.iter().map(|&(a, b, c)| [a, b, c][col]).collect();
            sequence.sort_unstable();
            assert_eq!(sequence, (0..16 * 2 * 4 * 6).collect::<Vec<_>>());
        }
    }
    #[test]
    fn noncausal_attention_reads_future_and_padded_keys_across_workers() {
        let mut attention =
            Attention::new(ComputePolicy::Cpu, 2, Arc::new(ComputePool::new(3))).unwrap();
        let q = vec![0.; 2 * DIM];
        let k = vec![0.; 3 * DIM];
        let mut v = vec![0.; 3 * DIM];
        v[DIM..2 * DIM].fill(6.);
        let output = attention.forward(&q, &k, &v).unwrap();
        assert!(output.iter().all(|&x| (x - 2.).abs() < 1e-6));
    }
    #[test]
    fn time_embedding_concatenates_cosines_before_sines() {
        let e = timestep_embedding(1);
        assert_eq!((e[0], e[128]), (1f64.cos() as f32, 1f64.sin() as f32));
        assert!((e[64] - 0.01f64.cos() as f32).abs() < 1e-7);
        assert!((e[192] - 0.01f64.sin() as f32).abs() < 1e-7);
    }
    #[test]
    fn the_parallel_rotation_matches_the_single_threaded_one_bit_for_bit() {
        let pool = ComputePool::new(4);
        let rot = Rotation::new([2, 2, 2]);
        let mut serial = vec![0.; 8 * DIM];
        for (index, pair) in serial.chunks_exact_mut(2).enumerate() {
            pair[0] = index as f32 * 0.25;
            pair[1] = 1. + (index as f32 * 0.5).sin();
        }
        let mut parallel = serial.clone();
        rot.apply(&mut serial);
        rot.apply_parallel(&pool, &mut parallel);
        assert_eq!(serial, parallel);
    }

    #[test]
    fn rotary_splits_use_independent_bases_and_grid_coordinates() {
        let rot = Rotation::new([2, 2, 2]);
        let mut data = vec![0.; 8 * DIM];
        for pair in data.chunks_exact_mut(2) {
            pair[0] = 1.;
        }
        rot.apply(&mut data);
        for (token, axis) in [(4, 0), (2, 1), (1, 2)] {
            let expected = [0, 22, 43][axis];
            for p in 0..64 {
                let angle = if (expected..expected + Rotation::PAIRS[axis]).contains(&p) {
                    10000f64.powf(-((p - expected) as f64) / Rotation::PAIRS[axis] as f64)
                } else {
                    0.
                };
                assert!((data[token * DIM + 2 * p + 1] - angle.sin() as f32).abs() < 1e-6);
            }
        }
    }
}
