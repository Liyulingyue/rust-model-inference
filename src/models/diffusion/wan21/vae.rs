//! Wan2.1 causal video decoder. Each iteration consumes one latent frame.
use crate::core::tensor::{load_f32_tensor_flat, require_tensor_meta, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::{
    attention_online, conv3d_output_shape, conv3d_with_options_into, AttentionSpec, Conv3dSpec,
};

const MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
const STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];

/// Temporary: where the decoder's time goes.
pub(crate) static VAE_PROFILE: [std::sync::atomic::AtomicU64; 16] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

pub(crate) static ALLOC_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn profile_add(slot: usize, seconds: f64) {
    VAE_PROFILE[slot].fetch_add((seconds * 1e9) as u64, std::sync::atomic::Ordering::Relaxed);
}

struct Video {
    data: Vec<f32>,
    shape: [usize; 4],
}

impl Drop for Video {
    fn drop(&mut self) {
        // The tensor goes back to the pool, so the next one of the same size
        // finds its pages where they are.
        give_buffer(std::mem::take(&mut self.data));
    }
}

/// The buffers the decoder's tensors come from.
///
/// The decoder builds tensors of hundreds of megabytes, and a buffer the
/// allocator hands back gives its pages to the system: the next one faults
/// them in again, and the decode spends more time on the pages than on the
/// convolution. The pool keeps them.
static POOL: std::sync::Mutex<Vec<Vec<f32>>> = std::sync::Mutex::new(Vec::new());

/// The most buffers the pool keeps.
///
/// The decoder holds a few tensors at once, so a handful of buffers is
/// enough; the rest would only keep memory that nothing needs.
const POOL_BUFFERS: usize = 16;

/// The bytes the pool keeps at most.
const POOL_BUDGET: usize = 4 << 30;

/// The bytes the pool keeps.
///
/// The pool's pages are the ones the decoder would fault in again, so it
/// keeps as many as the decoder's own tensors need and no more: a machine
/// with little memory keeps less.
fn pool_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        #[cfg(target_os = "linux")]
        if let Ok(memory) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(total) = memory.lines().find_map(|line| {
                let rest = line.strip_prefix("MemTotal:")?;
                rest.split_whitespace().next()?.parse::<u64>().ok()
            }) {
                // An eighth of the memory, and at least a gigabyte.
                return POOL_BUDGET.min((total as usize * 1024 / 8).max(1 << 30));
            }
        }
        POOL_BUDGET
    })
}

/// The smallest buffer the pool keeps.
///
/// The small tensors are cheap to make, and the pool's slots are for the
/// big ones.
const POOL_MINIMUM: usize = 1 << 18;

/// A buffer of `len` values, from the pool when it has one.
///
/// The values in it are the ones the last tensor had: every caller writes
/// all of them before they are read.
fn take_buffer(len: usize) -> Vec<f32> {
    let mut pool = POOL.lock().unwrap_or_else(|error| error.into_inner());
    // The smallest buffer that fits: a big one is worth keeping for the
    // big tensors.
    let mut best: Option<usize> = None;
    for (index, buffer) in pool.iter().enumerate() {
        if buffer.capacity() >= len
            && best.is_none_or(|chosen| buffer.capacity() < pool[chosen].capacity())
        {
            best = Some(index);
        }
    }
    if let Some(index) = best {
        let mut buffer = pool.remove(index);
        if buffer.len() > len {
            buffer.truncate(len);
        } else {
            buffer.resize(len, 0.0);
        }
        return buffer;
    }
    vec![0.0; len]
}

/// A buffer back to the pool.
fn give_buffer(buffer: Vec<f32>) {
    if buffer.capacity() < POOL_MINIMUM {
        return;
    }
    let mut pool = POOL.lock().unwrap_or_else(|error| error.into_inner());
    pool.push(buffer);
    // The pool keeps the buffers in the order they come back, so the ones
    // the decoder asks for again and again stay in it.
    let mut total = 0usize;
    let mut keep = 0usize;
    for buffer in pool.iter() {
        if keep >= POOL_BUFFERS || total + buffer.capacity() > pool_budget() {
            break;
        }
        total += buffer.capacity();
        keep += 1;
    }
    pool.truncate(keep);
}

#[derive(Default)]
struct History {
    // Two preceding input frames per channel, including left zero padding.
    frames: Vec<f32>,
}

fn tensor(s: &dyn TensorSource, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let name = format!("vae.{name}");
    let dims: Vec<_> = shape.iter().rev().map(|&v| v as u64).collect();
    require_tensor_meta(s, &name, &dims, &[GGMLType::F32])?;
    load_f32_tensor_flat(s, &name, shape.iter().product())
}

struct Conv {
    weights: Vec<f32>,
    bias: Vec<f32>,
    shape: [usize; 5],
}

impl Conv {
    fn load(s: &dyn TensorSource, name: &str, dims: &[usize]) -> Result<Self, String> {
        let shape = match *dims {
            [o, i, h, w] => [o, i, 1, h, w],
            [o, i, t, h, w] => [o, i, t, h, w],
            _ => return Err(format!("invalid decoder convolution shape {dims:?}")),
        };
        Ok(Self {
            weights: tensor(s, &format!("{name}.weight"), dims)?,
            bias: tensor(s, &format!("{name}.bias"), &dims[..1])?,
            shape,
        })
    }

    fn run(
        &self,
        x: &Video,
        history: Option<&mut History>,
        pool: &ComputePool,
        scratch: &mut Vec<f32>,
    ) -> Result<Video, String> {
        let [c, t, h, w] = x.shape;
        let [_, _, kt, kh, kw] = self.shape;
        let plane = h * w;
        let join_start = std::time::Instant::now();
        let (data, depth) = if let Some(history) = history {
            let prior = kt - 1;
            let depth = t + prior;
            history.frames.resize(c * prior * plane, 0.);
            // The joined tensor is the biggest the decoder builds, and it is
            // built once per frame: a buffer that is asked for again gives
            // its pages back to the system, and the next one faults them in
            // again. The decoder's scratch keeps one buffer for the whole
            // decode.
            let needed = c * depth * plane;
            if scratch.len() < needed {
                scratch.resize(needed, 0.);
            }
            let joined = &mut scratch[..needed];
            // The channels are independent of each other, so the threads
            // take a channel each: the widest join moves nine hundred
            // megabytes, and one thread moves about four gigabytes a
            // second.
            let workers = pool.n_threads().min(c);
            let chunk = c.div_ceil(workers);
            let joined_ptr = joined.as_mut_ptr();
            let history_ptr = history.frames.as_mut_ptr();
            let current_ptr = x.data.as_ptr();
            pool.compute(move |worker, _| {
                if worker >= workers {
                    return;
                }
                let first = worker * chunk;
                let last = (first + chunk).min(c);
                for channel in first..last {
                    // SAFETY: the worker owns the channel, so the values it
                    // writes are the ones no other worker writes.
                    let saved = unsafe {
                        std::slice::from_raw_parts_mut(
                            history_ptr.add(channel * prior * plane),
                            prior * plane,
                        )
                    };
                    let current = unsafe {
                        std::slice::from_raw_parts(current_ptr.add(channel * t * plane), t * plane)
                    };
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(
                            joined_ptr.add(channel * depth * plane),
                            depth * plane,
                        )
                    };
                    out[..prior * plane].copy_from_slice(saved);
                    out[prior * plane..].copy_from_slice(current);
                    // The history becomes the last frames of the joined tensor.
                    saved.copy_from_slice(&out[depth * plane - prior * plane..]);
                }
            });
            (&joined[..], depth)
        } else {
            (&x.data[..], t)
        };
        let join_time = join_start.elapsed().as_secs_f64();
        if std::env::var_os("RMI_WAN_STEP_TIME").is_some() {
            eprintln!(
                "[CONV-SHAPE] in_c={} out_c={} kt={} kh={} kw={} depth={} h={} w={} join={:.3}s",
                c, self.shape[0], kt, kh, kw, depth, h, w, join_time,
            );
        }
        let spec = Conv3dSpec {
            padding: [0, kh / 2, kw / 2],
            ..Default::default()
        };
        let shape = conv3d_output_shape([c, depth, h, w], self.shape, spec)?;
        let len = shape.iter().product::<usize>();
        let mut output = take_buffer(len);
        conv3d_with_options_into(
            pool,
            data,
            [c, depth, h, w],
            &self.weights,
            self.shape,
            Some(&self.bias),
            spec,
            &mut output,
        )?;
        Ok(Video {
            data: output,
            shape,
        })
    }
}

/// The sum of the squares of a video's channels, over the pool's threads.
///
/// The sum of one pixel runs over the channels in order, so the threads
/// take the pixels and not the channels: every pixel keeps the sum, and
/// the arithmetic, the single-threaded kernel gives it.
fn channel_square_sums(pool: &ComputePool, data: &[f32], scales: &mut [f32], c: usize, n: usize) {
    let workers = pool.n_threads();
    if workers <= 1 || n < 1 << 12 {
        for channel in data.chunks_exact(n) {
            for (sum, &value) in scales.iter_mut().zip(channel) {
                *sum += value * value;
            }
        }
        return;
    }
    let chunk = n.div_ceil(workers);
    let data_ptr = data.as_ptr();
    let scale_ptr = scales.as_mut_ptr();
    pool.compute(move |worker, _| {
        if worker >= workers {
            return;
        }
        let start = worker * chunk;
        let end = (start + chunk).min(n);
        if start >= end {
            return;
        }
        // SAFETY: the worker owns the pixels [start, end), so the scales it
        // writes are the ones no other worker writes.
        let mine = unsafe { std::slice::from_raw_parts_mut(scale_ptr.add(start), end - start) };
        for channel in 0..c {
            let base = channel * n;
            for (offset, sum) in mine.iter_mut().enumerate() {
                let value = unsafe { *data_ptr.add(base + start + offset) };
                *sum += value * value;
            }
        }
    });
}

/// Scale and activate one channel of the decoder's normalization.
///
/// The scale of a pixel and the activation of a value are numbers of their
/// own, so the four values of a vector keep the bits the single-threaded
/// kernel gives them: the vector form does the same multiplications, the
/// same exponential, the same sum and the same division, in the same order.
#[inline]
fn scale_channel(src: *const f32, dst: *mut f32, scales: *const f32, g: f32, n: usize, silu: bool) {
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        // SAFETY: the caller gives a valid channel of each buffer, and the
        // vector form does the same arithmetic as the scalar loop below.
        unsafe { scale_channel_neon(src, dst, scales, g, n, silu) };
        return;
    }
    unsafe {
        for pixel in 0..n {
            let value = *src.add(pixel);
            let mut value = value * (*scales.add(pixel) * g);
            if silu {
                value /= 1. + (-value).exp();
            }
            *dst.add(pixel) = value;
        }
    }
}

/// The vector form of [`scale_channel`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scale_channel_neon(
    src: *const f32,
    dst: *mut f32,
    scales: *const f32,
    g: f32,
    n: usize,
    silu: bool,
) {
    use std::arch::aarch64::*;
    let gv = vdupq_n_f32(g);
    let mut pixel = 0usize;
    if silu {
        let one = vdupq_n_f32(1.0);
        while pixel + 4 <= n {
            let scale = vmulq_f32(vld1q_f32(scales.add(pixel)), gv);
            let value = vmulq_f32(vld1q_f32(src.add(pixel)), scale);
            let exponent = crate::ops::math::exp_exact::exp_four(vnegq_f32(value));
            let result = vdivq_f32(value, vaddq_f32(one, exponent));
            vst1q_f32(dst.add(pixel), result);
            pixel += 4;
        }
    } else {
        while pixel + 4 <= n {
            let scale = vmulq_f32(vld1q_f32(scales.add(pixel)), gv);
            let value = vmulq_f32(vld1q_f32(src.add(pixel)), scale);
            vst1q_f32(dst.add(pixel), value);
            pixel += 4;
        }
    }
    while pixel < n {
        let value = *src.add(pixel);
        let mut value = value * (*scales.add(pixel) * g);
        if silu {
            value /= 1. + (-value).exp();
        }
        *dst.add(pixel) = value;
        pixel += 1;
    }
}

/// The scale of a pixel and the activation of a value, in place.
///
/// The scale of a pixel is a number of its own and the activation of a
/// value is a number of its own, so the threads take the channels and
/// every value keeps the bits the single-threaded kernel gives it.
fn apply_scale_in_place(
    pool: &ComputePool,
    data: &mut [f32],
    scales: &[f32],
    gamma: &[f32],
    silu: bool,
    c: usize,
    n: usize,
) {
    let workers = pool.n_threads();
    if workers <= 1 || data.len() < 1 << 12 {
        let scale_ptr = scales.as_ptr();
        let src_ptr = data.as_ptr();
        let dst_ptr = data.as_mut_ptr();
        for (channel, &g) in gamma.iter().enumerate().take(c) {
            let base = channel * n;
            scale_channel(
                unsafe { src_ptr.add(base) },
                unsafe { dst_ptr.add(base) },
                scale_ptr,
                g,
                n,
                silu,
            );
        }
        return;
    }
    let chunk = c.div_ceil(workers);
    let scale_ptr = scales.as_ptr();
    let data_ptr = data.as_mut_ptr();
    pool.compute(move |worker, _| {
        if worker >= workers {
            return;
        }
        let start = worker * chunk;
        let end = (start + chunk).min(c);
        if start >= end {
            return;
        }
        for (offset, &g) in gamma[start..end].iter().enumerate() {
            // SAFETY: the worker owns the channels [start, end), so the
            // values it writes are the ones no other worker writes.
            let base = (start + offset) * n;
            scale_channel(
                unsafe { data_ptr.add(base) },
                unsafe { data_ptr.add(base) },
                scale_ptr,
                g,
                n,
                silu,
            );
        }
    });
}

/// The scale of a pixel and the activation of a value, into a new tensor.
///
/// The source and the destination are separate buffers, so the threads take
/// the channels of both and every value keeps the bits the single-threaded
/// kernel gives it.
fn apply_scale_copy(
    pool: &ComputePool,
    src: &[f32],
    dst: &mut [f32],
    scales: &[f32],
    gamma: &[f32],
    silu: bool,
    c: usize,
    n: usize,
) {
    let workers = pool.n_threads();
    if workers <= 1 || src.len() < 1 << 12 {
        let scale_ptr = scales.as_ptr();
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        for (channel, &g) in gamma.iter().enumerate().take(c) {
            let base = channel * n;
            scale_channel(
                unsafe { src_ptr.add(base) },
                unsafe { dst_ptr.add(base) },
                scale_ptr,
                g,
                n,
                silu,
            );
        }
        return;
    }
    let chunk = c.div_ceil(workers);
    let scale_ptr = scales.as_ptr();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    pool.compute(move |worker, _| {
        if worker >= workers {
            return;
        }
        let start = worker * chunk;
        let end = (start + chunk).min(c);
        if start >= end {
            return;
        }
        for (offset, &g) in gamma[start..end].iter().enumerate() {
            // SAFETY: the worker owns the channels [start, end) of both
            // buffers, so the values it writes are the ones no other worker
            // writes.
            let base = (start + offset) * n;
            scale_channel(
                unsafe { src_ptr.add(base) },
                unsafe { dst_ptr.add(base) },
                scale_ptr,
                g,
                n,
                silu,
            );
        }
    });
}

/// The decoder's normalization, in place.
///
/// The scale of a pixel is the sum of the squares of its channels, and the
/// sum runs over the channels in order, so the threads take the pixels and
/// not the channels: every pixel keeps the sum, and the arithmetic, the
/// single-threaded kernel gives it.
fn normalize(pool: &ComputePool, x: &mut Video, gamma: &[f32], silu: bool) {
    let [c, t, h, w] = x.shape;
    let n = t * h * w;
    let mut scales = vec![0f32; n];
    channel_square_sums(pool, &x.data, &mut scales, c, n);
    for scale in &mut scales {
        *scale = (c as f32).sqrt() / scale.sqrt().max(1e-12);
    }
    apply_scale_in_place(pool, &mut x.data, &scales, gamma, silu, c, n);
}

/// The decoder's normalization, into a new tensor.
///
/// The input stays whole, so a caller that needs the input afterwards --
/// the residual's shortcut -- needs no copy of it.
fn normalize_copy(pool: &ComputePool, x: &Video, gamma: &[f32], silu: bool) -> Video {
    let [c, t, h, w] = x.shape;
    let n = t * h * w;
    let mut scales = vec![0f32; n];
    channel_square_sums(pool, &x.data, &mut scales, c, n);
    for scale in &mut scales {
        *scale = (c as f32).sqrt() / scale.sqrt().max(1e-12);
    }
    let mut data = take_buffer(x.data.len());
    apply_scale_copy(pool, &x.data, &mut data, &scales, gamma, silu, c, n);
    Video {
        data,
        shape: x.shape,
    }
}

/// The addition of a residual, over the pool's threads.
///
/// Every value is added to its own addend, so the threads take the values
/// and every value keeps the bits the single-threaded kernel gives it.
fn add_residual(pool: &ComputePool, data: &mut [f32], addend: &[f32]) {
    let workers = pool.n_threads();
    if workers <= 1 || data.len() < 1 << 12 {
        for (value, &s) in data.iter_mut().zip(addend) {
            *value += s;
        }
        return;
    }
    let chunk = data.len().div_ceil(workers);
    let data_ptr = data.as_mut_ptr();
    let addend_ptr = addend.as_ptr();
    let len = data.len();
    pool.compute(move |worker, _| {
        if worker >= workers {
            return;
        }
        let start = worker * chunk;
        let end = (start + chunk).min(len);
        if start >= end {
            return;
        }
        // SAFETY: the worker owns the values [start, end), so the values it
        // writes are the ones no other worker writes.
        let mine = unsafe { std::slice::from_raw_parts_mut(data_ptr.add(start), end - start) };
        let theirs = unsafe { std::slice::from_raw_parts(addend_ptr.add(start), end - start) };
        for (value, &s) in mine.iter_mut().zip(theirs) {
            *value += s;
        }
    });
}

struct Residual {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    conv1: Conv,
    conv2: Conv,
    shortcut: Option<Conv>,
}
impl Residual {
    fn load(s: &dyn TensorSource, name: &str, i: usize, o: usize) -> Result<Self, String> {
        let r = format!("{name}.residual");
        Ok(Self {
            norm1: tensor(s, &format!("{r}.0.gamma"), &[i, 1, 1, 1])?,
            norm2: tensor(s, &format!("{r}.3.gamma"), &[o, 1, 1, 1])?,
            conv1: Conv::load(s, &format!("{r}.2"), &[o, i, 3, 3, 3])?,
            conv2: Conv::load(s, &format!("{r}.6"), &[o, o, 3, 3, 3])?,
            shortcut: if i != o {
                Some(Conv::load(
                    s,
                    &format!("{name}.shortcut"),
                    &[o, i, 1, 1, 1],
                )?)
            } else {
                None
            },
        })
    }
    fn run(
        &self,
        mut x: Video,
        cache: &mut [History; 2],
        pool: &ComputePool,
        scratch: &mut Vec<f32>,
    ) -> Result<Video, String> {
        // The normalization writes a new tensor, so the input stays whole:
        // the shortcut's input and the residual's addend are the input
        // itself, and neither needs a copy of it.
        let profile = std::env::var_os("RMI_WAN_STEP_TIME").is_some();
        let mut now = std::time::Instant::now();
        let normalized = normalize_copy(pool, &x, &self.norm1, true);
        let skip = match &self.shortcut {
            Some(conv) => {
                let mut shortcut = conv.run(&x, None, pool, scratch)?;
                std::mem::take(&mut shortcut.data)
            }
            None => std::mem::take(&mut x.data),
        };
        if profile {
            profile_add(0, now.elapsed().as_secs_f64());
            now = std::time::Instant::now();
        }
        let mut x = self
            .conv1
            .run(&normalized, Some(&mut cache[0]), pool, scratch)?;
        if profile {
            profile_add(2, now.elapsed().as_secs_f64());
            now = std::time::Instant::now();
        }
        normalize(pool, &mut x, &self.norm2, true);
        if profile {
            profile_add(3, now.elapsed().as_secs_f64());
            now = std::time::Instant::now();
        }
        let mut x = self.conv2.run(&x, Some(&mut cache[1]), pool, scratch)?;
        if profile {
            profile_add(4, now.elapsed().as_secs_f64());
            now = std::time::Instant::now();
        }
        add_residual(pool, &mut x.data, &skip);
        if profile {
            profile_add(5, now.elapsed().as_secs_f64());
        }
        Ok(x)
    }
}

struct Attention {
    norm: Vec<f32>,
    qkv: Conv,
    proj: Conv,
}
impl Attention {
    fn run(
        &self,
        mut x: Video,
        pool: &ComputePool,
        scratch: &mut Vec<f32>,
    ) -> Result<Video, String> {
        // The middle block runs before temporal expansion.
        let [c, t, h, w] = x.shape;
        debug_assert_eq!(t, 1);
        // The normalization writes a new tensor, so the input stays whole:
        // the residual's addend is the input itself, and it needs no copy.
        let profile = std::env::var_os("RMI_WAN_STEP_TIME").is_some();
        let mut now = std::time::Instant::now();
        let mut normalized = normalize_copy(pool, &x, &self.norm, false);
        let residual = std::mem::take(&mut x.data);
        let projected = self.qkv.run(&normalized, None, pool, scratch)?;
        if profile {
            profile_add(9, now.elapsed().as_secs_f64());
            now = std::time::Instant::now();
        }
        let n = h * w;
        let rows: Vec<Vec<f32>> = projected
            .data
            .chunks_exact(c * n)
            .map(|channels| {
                (0..n * c)
                    .map(|idx| channels[(idx % c) * n + idx / c])
                    .collect()
            })
            .collect();
        if profile {
            profile_add(10, now.elapsed().as_secs_f64());
            now = std::time::Instant::now();
        }
        let attended = attention_online(
            &rows[0],
            &rows[1],
            &rows[2],
            AttentionSpec {
                query_tokens: n,
                key_tokens: n,
                query_heads: 1,
                key_value_heads: 1,
                head_dim: c,
                causal: false,
                scale: 1. / (c as f32).sqrt(),
            },
        )?;
        // The normalized tensor is spent: the attention result takes its
        // place, so the tensor is written over instead of a new one.
        for (idx, v) in normalized.data.iter_mut().enumerate() {
            *v = attended[(idx % n) * c + idx / n];
        }
        if profile {
            profile_add(11, now.elapsed().as_secs_f64());
            now = std::time::Instant::now();
        }
        let mut x = self.proj.run(&normalized, None, pool, scratch)?;
        if profile {
            profile_add(13, now.elapsed().as_secs_f64());
        }
        add_residual(pool, &mut x.data, &residual);
        Ok(x)
    }
}

/// The temporal upsample's copy, over the pool's threads.
///
/// The copy moves whole planes around, so the threads take the planes and
/// every value keeps the bits the single-threaded kernel gives it.
fn temporal_upsample_copy(
    pool: &ComputePool,
    src: &[f32],
    dst: &mut [f32],
    planes: usize,
    plane: usize,
) {
    let workers = pool.n_threads();
    if workers <= 1 || planes < 1 << 12 {
        for index in 0..planes {
            let start = index * plane;
            dst[start..start + plane].copy_from_slice(&src[start..start + plane]);
        }
        return;
    }
    let chunk = planes.div_ceil(workers);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    pool.compute(move |worker, _| {
        if worker >= workers {
            return;
        }
        let start = worker * chunk;
        let end = (start + chunk).min(planes);
        if start >= end {
            return;
        }
        // SAFETY: the worker owns the planes [start, end), so the values it
        // writes are the ones no other worker writes.
        let mine = unsafe {
            std::slice::from_raw_parts_mut(dst_ptr.add(start * plane), (end - start) * plane)
        };
        let theirs = unsafe {
            std::slice::from_raw_parts(src_ptr.add(start * plane), (end - start) * plane)
        };
        mine.copy_from_slice(theirs);
    });
}

fn temporal_upsample(
    x: Video,
    conv: &Conv,
    first: bool,
    history: &mut History,
    pool: &ComputePool,
    scratch: &mut Vec<f32>,
) -> Result<Video, String> {
    // The first latent bypasses the time convolution entirely, including its cache.
    if first {
        return Ok(x);
    }
    let [c, t, h, w] = x.shape;
    let plane = h * w;
    let doubled = conv.run(&x, Some(history), pool, scratch)?;
    // The output holds every plane of the doubled tensor twice, in the
    // order the decoder reads them: the channel, then the frame, then the
    // half of the pair.
    let mut data = vec![0f32; c * t * 2 * plane];
    for channel in 0..c {
        for frame in 0..t {
            for part in 0..2 {
                let source = ((part * c + channel) * t + frame) * plane;
                let target = ((channel * t + frame) * 2 + part) * plane;
                data[target..target + plane].copy_from_slice(&doubled.data[source..source + plane]);
            }
        }
    }
    Ok(Video {
        data,
        shape: [c, 2 * t, h, w],
    })
}

/// The spatial upsample's copy, over the pool's threads.
///
/// The copy repeats every value and every row, so the threads take the
/// rows and every value keeps the bits the single-threaded kernel gives it.
fn spatial_upsample_copy(pool: &ComputePool, src: &[f32], dst: &mut [f32], rows: usize, w: usize) {
    let workers = pool.n_threads();
    if workers <= 1 || rows < 1 << 12 {
        for row in 0..rows {
            let source = &src[row * w..(row + 1) * w];
            let target = &mut dst[row * 4 * w..(row + 1) * 4 * w];
            for (index, &value) in source.iter().enumerate() {
                target[2 * index] = value;
                target[2 * index + 1] = value;
            }
            let (head, tail) = target.split_at_mut(2 * w);
            tail.copy_from_slice(head);
        }
        return;
    }
    let chunk = rows.div_ceil(workers);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    pool.compute(move |worker, _| {
        if worker >= workers {
            return;
        }
        let start = worker * chunk;
        let end = (start + chunk).min(rows);
        if start >= end {
            return;
        }
        // SAFETY: the worker owns the rows [start, end), so the values it
        // writes are the ones no other worker writes.
        let mine = unsafe {
            std::slice::from_raw_parts_mut(dst_ptr.add(start * 4 * w), (end - start) * 4 * w)
        };
        let theirs =
            unsafe { std::slice::from_raw_parts(src_ptr.add(start * w), (end - start) * w) };
        for (row, source) in theirs.chunks_exact(w).enumerate() {
            let target = &mut mine[row * 4 * w..(row + 1) * 4 * w];
            for (index, &value) in source.iter().enumerate() {
                target[2 * index] = value;
                target[2 * index + 1] = value;
            }
            let (head, tail) = target.split_at_mut(2 * w);
            tail.copy_from_slice(head);
        }
    });
}

fn spatial_upsample(
    pool: &ComputePool,
    x: Video,
    conv: &Conv,
    scratch: &mut Vec<f32>,
) -> Result<Video, String> {
    let [c, t, h, w] = x.shape;
    let rows = c * t * h;
    let mut data = take_buffer(rows * 4 * w);
    spatial_upsample_copy(pool, &x.data, &mut data, rows, w);
    conv.run(
        &Video {
            data,
            shape: [c, t, 2 * h, 2 * w],
        },
        None,
        pool,
        scratch,
    )
}

struct Stage {
    blocks: Vec<Residual>,
    time: Option<Conv>,
    space: Option<Conv>,
}
pub(super) struct Decoder {
    post: Conv,
    input: Conv,
    middle: [Residual; 2],
    attn: Attention,
    stages: Vec<Stage>,
    norm: Vec<f32>,
    head: Conv,
}
impl Decoder {
    pub(super) fn load(s: &dyn TensorSource) -> Result<Self, String> {
        let mut stages = Vec::new();
        let mut index = 0;
        let mut input = 384;
        for (stage, channels) in [384, 384, 192, 96].into_iter().enumerate() {
            let mut blocks = Vec::new();
            for _ in 0..3 {
                blocks.push(Residual::load(
                    s,
                    &format!("decoder.upsamples.{index}"),
                    input,
                    channels,
                )?);
                input = channels;
                index += 1;
            }
            let name = format!("decoder.upsamples.{index}");
            let time = if stage < 2 {
                Some(Conv::load(
                    s,
                    &format!("{name}.time_conv"),
                    &[channels * 2, channels, 3, 1, 1],
                )?)
            } else {
                None
            };
            let space = if stage < 3 {
                input = channels / 2;
                index += 1;
                Some(Conv::load(
                    s,
                    &format!("{name}.resample.1"),
                    &[input, channels, 3, 3],
                )?)
            } else {
                None
            };
            stages.push(Stage {
                blocks,
                time,
                space,
            });
        }
        Ok(Self {
            post: Conv::load(s, "conv2", &[16, 16, 1, 1, 1])?,
            input: Conv::load(s, "decoder.conv1", &[384, 16, 3, 3, 3])?,
            middle: [
                Residual::load(s, "decoder.middle.0", 384, 384)?,
                Residual::load(s, "decoder.middle.2", 384, 384)?,
            ],
            attn: Attention {
                norm: tensor(s, "decoder.middle.1.norm.gamma", &[384, 1, 1])?,
                qkv: Conv::load(s, "decoder.middle.1.to_qkv", &[1152, 384, 1, 1])?,
                proj: Conv::load(s, "decoder.middle.1.proj", &[384, 384, 1, 1])?,
            },
            stages,
            norm: tensor(s, "decoder.head.0.gamma", &[96, 1, 1, 1])?,
            head: Conv::load(s, "decoder.head.2", &[3, 96, 3, 3, 3])?,
        })
    }

    pub(super) fn decode(
        &self,
        latent: &[f32],
        shape: [usize; 4],
        pool: &ComputePool,
    ) -> Result<Vec<f32>, String> {
        let [c, t, h, w] = shape;
        if c != 16
            || shape.contains(&0)
            || shape.iter().try_fold(1usize, |v, &s| v.checked_mul(s)) != Some(latent.len())
        {
            return Err(format!(
                "invalid Wan VAE latent dimensions {shape:?} for {} values",
                latent.len()
            ));
        }
        let frames = (t - 1)
            .checked_mul(4)
            .and_then(|v| v.checked_add(1))
            .ok_or("Wan VAE frame count overflow")?;
        let out_size = [3, frames, h, w, 64]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or("Wan VAE output size overflow")?;
        let mut output = vec![0.; out_size];
        let (mut input_cache, mut head_cache) = (History::default(), History::default());
        let mut mid_cache: [[History; 2]; 2] = Default::default();
        let mut block_cache: [[[History; 2]; 3]; 4] = Default::default();
        let mut time_cache: [History; 2] = Default::default();
        // One buffer for the joined tensor of every convolution of the
        // decode: the decoder builds it once per frame, and a fresh one
        // gives its pages back to the system every time.
        let mut scratch: Vec<f32> = Vec::new();
        let plane = h * w;
        let profile = std::env::var_os("RMI_WAN_STEP_TIME").is_some();
        let mut buckets = [0f64; 9];
        let mut now = std::time::Instant::now();
        let mut mark = |slot: usize, buckets: &mut [f64; 9]| {
            if profile {
                buckets[slot] += now.elapsed().as_secs_f64();
                now = std::time::Instant::now();
            }
        };
        for f in 0..t {
            let mut data = Vec::with_capacity(c * plane);
            for ch in 0..c {
                let offset = (ch * t + f) * plane;
                let inverse_std = 1. / STD[ch];
                data.extend(
                    latent[offset..offset + plane]
                        .iter()
                        .map(|v| v / inverse_std + MEAN[ch]),
                );
            }
            let x = self.post.run(
                &Video {
                    data,
                    shape: [c, 1, h, w],
                },
                None,
                pool,
                &mut scratch,
            )?;
            mark(0, &mut buckets);
            let x = self
                .input
                .run(&x, Some(&mut input_cache), pool, &mut scratch)?;
            mark(1, &mut buckets);
            let x = self.middle[0].run(x, &mut mid_cache[0], pool, &mut scratch)?;
            mark(2, &mut buckets);
            let x = self.attn.run(x, pool, &mut scratch)?;
            mark(3, &mut buckets);
            let mut x = self.middle[1].run(x, &mut mid_cache[1], pool, &mut scratch)?;
            mark(4, &mut buckets);
            for (stage_idx, stage) in self.stages.iter().enumerate() {
                for (block, history) in stage.blocks.iter().zip(&mut block_cache[stage_idx]) {
                    x = block.run(x, history, pool, &mut scratch)?;
                }
                mark(5, &mut buckets);
                if let Some(conv) = &stage.time {
                    x = temporal_upsample(
                        x,
                        conv,
                        f == 0,
                        &mut time_cache[stage_idx],
                        pool,
                        &mut scratch,
                    )?;
                }
                mark(6, &mut buckets);
                if let Some(conv) = &stage.space {
                    x = spatial_upsample(pool, x, conv, &mut scratch)?;
                }
                mark(7, &mut buckets);
            }
            normalize(pool, &mut x, &self.norm, true);
            let rgb = self
                .head
                .run(&x, Some(&mut head_cache), pool, &mut scratch)?;
            mark(8, &mut buckets);
            let pos = if f == 0 { 0 } else { 1 + 4 * (f - 1) };
            let pixels = plane * 64;
            for (ch, src) in rgb.data.chunks_exact(rgb.shape[1] * pixels).enumerate() {
                let offset = (ch * frames + pos) * pixels;
                for (dst, &value) in output[offset..].iter_mut().zip(src) {
                    *dst = value.clamp(-1., 1.);
                }
            }
        }
        if profile {
            eprintln!(
                "[WAN-VAE-PROFILE] post={:.2}s input={:.2}s middle0={:.2}s attn={:.2}s \
                 middle1={:.2}s blocks={:.2}s time_up={:.2}s space_up={:.2}s",
                buckets[0],
                buckets[1],
                buckets[2],
                buckets[3],
                buckets[4],
                buckets[5],
                buckets[6],
                buckets[7],
            );
            let inner: Vec<f64> = VAE_PROFILE
                .iter()
                .map(|value| value.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9)
                .collect();
            eprintln!(
                "[WAN-VAE-PROFILE] skip={:.2}s norm1={:.2}s conv1={:.2}s norm2={:.2}s \
                 conv2={:.2}s add={:.2}s",
                inner[0], inner[1], inner[2], inner[3], inner[4], inner[5],
            );
            eprintln!(
                "[WAN-VAE-PROFILE] attn_qkv={:.2}s attn_shuffle={:.2}s attn_run={:.2}s \
                 attn_proj={:.2}s",
                inner[9], inner[10], inner[11], inner[13],
            );
        }
        Ok(output)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    // The fixture contains three nonconstant latent frames, exercising the first
    // temporal hop, the second hop, both cache rollovers, and spatial attention.
    #[test]
    #[ignore = "set WAN21_GGUF to a converted official checkpoint"]
    fn decoder_matches_official_cpu() {
        use crate::core::loader::GGUFLoader;
        let loader = GGUFLoader::from_file(std::env::var("WAN21_GGUF").unwrap()).unwrap();
        let decoder = Decoder::load(&loader).unwrap();
        let latent: Vec<_> = (0..192).map(|i| ((i % 31) as f32 - 15.) / 8.).collect();
        let got = decoder
            .decode(&latent, [16, 3, 2, 2], &ComputePool::new(4))
            .unwrap();
        let expected: Vec<_> = include_bytes!("fixtures/vae_cpu.f32")
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(got.len(), expected.len());
        let mut max_abs = 0f32;
        let mut sq_error = 0f64;
        let mut sq_reference = 0f64;
        for (&value, &reference) in got.iter().zip(&expected) {
            assert!(value.is_finite());
            let delta = value - reference;
            max_abs = max_abs.max(delta.abs());
            sq_error += f64::from(delta).powi(2);
            sq_reference += f64::from(reference).powi(2);
        }
        let relative_rmse = (sq_error / sq_reference).sqrt();
        eprintln!(
            "Wan VAE official CPU comparison: max_abs={max_abs}, relative_rmse={relative_rmse}"
        );
        assert!(max_abs < 0.003 && relative_rmse < 0.001);
    }

    #[test]
    fn cached_convolution_keeps_two_frames_per_channel() {
        let pool = ComputePool::new(1);
        let conv = Conv {
            weights: vec![1., 2., 3., 4., 5., 6.],
            bias: vec![0.],
            shape: [1, 2, 3, 1, 1],
        };
        let mut history = History::default();
        let mut scratch: Vec<f32> = Vec::new();
        let mut got = Vec::new();
        for (a, b) in [(1., 10.), (2., 20.), (3., 30.)] {
            let x = Video {
                data: vec![a, b],
                shape: [2, 1, 1, 1],
            };
            let out = conv
                .run(&x, Some(&mut history), &pool, &mut scratch)
                .unwrap();
            got.extend(out.data.iter().copied());
        }
        assert_eq!(got, [63., 178., 334.]);
    }

    #[test]
    fn temporal_upsampling_skips_first_frame_and_starts_with_empty_history() {
        let pool = ComputePool::new(1);
        let conv = Conv {
            weights: vec![1., 1., 1., 0., 0., 2.],
            bias: vec![0., 0.],
            shape: [2, 1, 3, 1, 1],
        };
        let mut history = History::default();
        let mut scratch: Vec<f32> = Vec::new();
        let input = |frames: &[f32]| Video {
            data: frames.to_vec(),
            shape: [1, frames.len(), 1, 1],
        };
        let first = temporal_upsample(input(&[7.]), &conv, true, &mut history, &pool, &mut scratch)
            .unwrap();
        assert_eq!(first.data, [7.]);
        let next = temporal_upsample(
            input(&[3., 5.]),
            &conv,
            false,
            &mut history,
            &pool,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(next.data, [3., 6., 8., 10.]);
        let last = temporal_upsample(
            input(&[4.]),
            &conv,
            false,
            &mut history,
            &pool,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(last.data, [12., 8.]);
    }
}
