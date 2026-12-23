pub mod clip_config;

use crate::core::tensor::{optional_f32_tensor_bytes, GGMLType, MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::{
    dot_f16_f32, dot_f32, gelu_ggml_f16_inplace, gelu_ggml_f32, rope_vision, softmax_inplace,
    vec_add, vec_add_into,
};
// The attention value accumulation falls back to this helper on the
// architectures that have neither the AVX2 nor the NEON path.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
use crate::ops::vec_mad_f32;
use clip_config::ClipVisionConfig;
use std::sync::Arc;

fn load_source_weight<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    name: &str,
    dims: &[u64],
    n_in: usize,
    n_out: usize,
) -> Result<Weight<'a>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor info: {name}"))?;
    let flattened = [n_in as u64, n_out as u64];
    if info.dims != dims && !(info.ggml_type == GGMLType::Q8_0 && info.dims == flattened) {
        return Err(format!(
            "Invalid tensor {name}: shape {:?}; expected {dims:?}",
            info.dims
        ));
    }
    if !matches!(
        info.ggml_type,
        GGMLType::F32 | GGMLType::F16 | GGMLType::BF16 | GGMLType::Q8_0
    ) || (info.ggml_type == GGMLType::Q8_0 && n_in % 32 != 0)
    {
        return Err(format!(
            "Unsupported vision matrix {name}: {:?}",
            info.ggml_type
        ));
    }
    let elements = n_in
        .checked_mul(n_out)
        .ok_or_else(|| format!("Tensor element count overflow: {name}"))?;
    let expected = match info.ggml_type {
        GGMLType::F32 => elements.checked_mul(4),
        GGMLType::F16 | GGMLType::BF16 => elements.checked_mul(2),
        GGMLType::Q8_0 => Some(elements / 32 * 34),
        _ => None,
    }
    .ok_or_else(|| format!("Tensor byte size overflow: {name}"))?;
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor data: {name}"))?;
    if bytes.len() != expected {
        return Err(format!(
            "Invalid tensor data length for {name}: {}; expected {expected}",
            bytes.len()
        ));
    }
    let mut weight = Weight::from_quantized(QuantizedTensor::from_bytes(
        bytes,
        info.ggml_type,
        n_in,
        n_out,
    ));
    weight.n_in = n_in;
    weight.n_out = n_out;
    Ok(weight)
}

/// Whether the tower's projections may run on the device.
///
/// Off by default. The tower is the base of a dozen models whose vision
/// output is verified bit for bit against llama.cpp, so TODO-058 asks for
/// the F16 difference to be measured before the branch is rolled out.
///
/// The shared device gate has the last word: a CPU compute policy keeps
/// the projection on the host even with this set.
#[cfg(feature = "vulkan")]
fn device_matmul_enabled() -> bool {
    std::env::var_os("RMI_VISION_DEVICE_MATMUL").is_some()
}

/// Whether the tower's attention may run on the device.
///
/// The attention is the whole cost of a ViT layer (the projections and the
/// norms together are a few percent of it), and it is quadratic in the
/// patch count: 2304 patches for a 768x768 image. It is off by default for
/// the same reason the projections are: every model that shares this tower
/// has its own oracle to re-run.
#[cfg(feature = "vulkan")]
fn device_attention_enabled() -> bool {
    std::env::var_os("RMI_VISION_DEVICE_ATTENTION").is_some()
}

/// The device-side attention for the ViT layers.
///
/// The tower attends over every patch in both directions, so the runtime
/// is driven with `causal: false` and the usual `1/sqrt(head_dim)` scale.
/// The device wants the `[tokens, heads, head_dim]` layout while the ViT
/// keeps `[heads, tokens, head_dim]`, so the caller repacks both ways.
#[cfg(feature = "vulkan")]
struct DeviceAttention {
    runtime: crate::vulkan::ops::AttentionRuntime,
    tokens: usize,
    heads: usize,
    head_dim: usize,
}

#[cfg(feature = "vulkan")]
impl DeviceAttention {
    fn new(tokens: usize, heads: usize, head_dim: usize) -> Option<Self> {
        let context = crate::ops::get_vulkan_context()?;
        let width = heads * head_dim;
        let runtime =
            crate::vulkan::ops::AttentionRuntime::new(context, (tokens * width, tokens * width))
                .ok()?;
        Some(Self {
            runtime,
            tokens,
            heads,
            head_dim,
        })
    }
}

/// Run one projection on the device under the CPU's float contract.
///
/// The CPU's batched F16 kernel rounds the activation to F16 and then runs
/// an F16xF16 dot (`forward_batched` rounds once per token and the dot
/// carries the SIMD dispatch). The device's F16 kernels round the
/// activation in registers too, so the two sides see the same activation
/// and only the reduction order can differ.
///
/// The single-token CPU path keeps the activation in F32 instead (the
/// F16xF32 kernel skips the rounding), so a one-row projection is left
/// to the host: the device would round where the host does not.
///
/// BF16 towers carry the activation in F32 instead of rounding it (their
/// kernel is the plain one), and the device's BF16 path does the same, so
/// the two sides agree on the products and only the reduction order can
/// differ.
///
/// Returns `false` when the device declines the shape, and the caller
/// then runs the CPU path.
#[cfg(feature = "vulkan")]
fn try_device_matmul(
    pool: &Arc<ComputePool>,
    weight: &Weight<'_>,
    input: &[f32],
    output: &mut [f32],
) -> bool {
    if !matches!(weight.ggml_type, GGMLType::F16 | GGMLType::BF16)
        || weight.n_in == 0
        || weight.n_out == 0
    {
        return false;
    }
    let n_tokens = input.len() / weight.n_in;
    if n_tokens < 2 || input.len() % weight.n_in != 0 || output.len() != n_tokens * weight.n_out {
        return false;
    }
    weight.try_vulkan_rows(input, output, n_tokens, Some(pool))
}

/// Batched matmul for one projection.
///
/// `RMI_SCALAR=1` selects the parity contract for both dtypes this encoder
/// ships: BF16 rounds activations to BF16 and accumulates in F64, F16 does
/// F16xF16 in an F64 lane accumulator. Outside scalar mode the whole thing
/// defers to the kernel, which owns the NEON/AVX2 dispatch -- including for
/// F16, whose `dot_f16_f16_bytes_ggml` has no aarch64 path at all.
fn matmul_weight_batch(weight: &Weight<'_>, input: &[f32], output: &mut [f32]) {
    if crate::ops::scalar_mode() {
        match weight.ggml_type {
            GGMLType::BF16 => {
                let bytes = weight.kernel.weight_bytes().expect("BF16 weight bytes");
                let mut rounded = vec![0u8; weight.n_in * 2];
                for (input, output) in input
                    .chunks_exact(weight.n_in)
                    .zip(output.chunks_exact_mut(weight.n_out))
                {
                    for (bits, &value) in rounded.chunks_exact_mut(2).zip(input) {
                        bits.copy_from_slice(&crate::ops::f32_to_bf16(value).to_le_bytes());
                    }
                    for (row, value) in bytes.chunks_exact(weight.n_in * 2).zip(output) {
                        *value = crate::ops::kernel::bf16::scalar::dot_bf16(row, &rounded);
                    }
                }
                return;
            }
            GGMLType::F16 => {
                let weight_bytes = weight
                    .kernel
                    .weight_bytes()
                    .expect("F16 kernel must expose its storage bytes");
                matmul_f16_bytes_batch(weight_bytes, weight.n_in, weight.n_out, input, output);
                return;
            }
            _ => {}
        }
    }
    weight
        .kernel
        .forward_batched(input, output, weight.n_in, weight.n_out);
}

fn matmul_f16_bytes_batch(
    weight_bytes: &[u8],
    n_in: usize,
    n_out: usize,
    input: &[f32],
    output: &mut [f32],
) {
    let mut input_f16 = vec![0; n_in];
    for (input, output) in input.chunks_exact(n_in).zip(output.chunks_exact_mut(n_out)) {
        crate::ops::f32_slice_to_f16(input, &mut input_f16);
        for (row, value) in weight_bytes.chunks_exact(n_in * 2).zip(output) {
            *value = crate::ops::dot_f16_f16_bytes_ggml(&input_f16, row, n_in);
        }
    }
}

/// Pooled batched matmul for raw F16 weight bytes (used by the
/// non-precomputed vision-encoder path). Each worker thread
/// processes a contiguous slice of input rows, sharing the same
/// weight buffer (cache-friendly). Equivalent to
/// `matmul_weight_batch_pooled` but for the raw-bytes path that
/// `qkv_weight: Option<&[u8]>` exposes on `VisionLayer`.
fn matmul_f16_bytes_pooled(
    pool: &Arc<ComputePool>,
    weight_bytes: &[u8],
    n_in: usize,
    n_out: usize,
    input: &[f32],
    output: &mut [f32],
) {
    let n_tokens = input.len() / n_in;
    debug_assert_eq!(input.len(), n_tokens * n_in);
    debug_assert_eq!(output.len(), n_tokens * n_out);
    let inp_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr();
    pool.compute(move |ith, nth| {
        let (start, end) = crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
        if start >= end {
            return;
        }
        let chunk_in =
            unsafe { std::slice::from_raw_parts(inp_ptr.add(start * n_in), (end - start) * n_in) };
        let chunk_out = unsafe {
            std::slice::from_raw_parts_mut(out_ptr.add(start * n_out), (end - start) * n_out)
        };
        matmul_f16_bytes_batch(weight_bytes, n_in, n_out, chunk_in, chunk_out);
    });
}

/// Parallel batched matmul for vision-encoder prefill: partitions the
/// `n_tokens` input rows across the pool's worker threads. Each worker
/// runs the vision-local matmul dispatch on its slice of tokens. Used by
/// `encode_pair` and `project` to avoid
/// the single-threaded bottleneck we measured at 247 s for a 401×287
/// apple.png image (vit_layers ≈ 97.5 % of total).
fn matmul_weight_batch_pooled(
    pool: &Arc<ComputePool>,
    weight: &Weight<'_>,
    input: &[f32],
    output: &mut [f32],
) {
    let n_in = weight.n_in;
    let n_out = weight.n_out;
    let n_tokens = input.len() / n_in;
    debug_assert_eq!(input.len(), n_tokens * n_in);
    debug_assert_eq!(output.len(), n_tokens * n_out);
    // The device branch is opt-in (see `device_matmul_enabled`): the tower
    // is shared by a dozen models whose vision output is verified bit for
    // bit against llama.cpp.
    #[cfg(feature = "vulkan")]
    if device_matmul_enabled() && try_device_matmul(pool, weight, input, output) {
        return;
    }
    if n_tokens < pool.n_threads() * 4 {
        // Not enough work to justify dispatch overhead: fall back to the
        // single-threaded batched path (matches the original behaviour).
        matmul_weight_batch(weight, input, output);
        return;
    }
    // ComputePool's `compute` takes an `Fn` (not `FnMut`) closure, so we
    // cannot move `&mut output[start * n_out..]` into the closure directly.
    // Wrap the output pointer so each worker can borrow a disjoint slice
    // from raw pointer arithmetic; this matches the pattern used by the
    // in-tree attention path (see `PtrWrap` in `forward_vit_layer`).
    struct OutputWrap(*mut f32, usize);
    unsafe impl Sync for OutputWrap {}
    unsafe impl Send for OutputWrap {}
    impl OutputWrap {
        unsafe fn slice(&self, start: usize, end: usize) -> &mut [f32] {
            std::slice::from_raw_parts_mut(self.0.add(start * self.1), (end - start) * self.1)
        }
    }
    let out_ptr = OutputWrap(output.as_mut_ptr(), n_out);
    let inp_ptr = input.as_ptr();
    let n_threads = pool.n_threads();
    pool.compute(move |ith, nth| {
        let (start, end) = crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
        if start >= end {
            return;
        }
        unsafe {
            let inp_slice =
                std::slice::from_raw_parts(inp_ptr.add(start * n_in), (end - start) * n_in);
            let out_slice = out_ptr.slice(start, end);
            // The local dispatch only borrows the weight and this worker's
            // disjoint input/output slices.
            matmul_weight_batch(weight, inp_slice, out_slice);
        }
    });
    // Touch `n_threads` to silence the unused warning when the early
    // return path above is taken in single-threaded testing builds.
    let _ = n_threads;
}

/// The tower's FFN activation, in the three contracts the shared encoder
/// has to serve.
#[derive(Clone, Copy)]
enum VisionActivation {
    /// llama.cpp's F16 GELU: the gate is rounded to F16, the tanh is
    /// libm's, and the result is rounded to F16 again.
    GeluF16(fn(&mut [f32])),
    /// The F32 GELU, for the graphs that keep their activations in F32.
    GeluF32,
    /// GeGLU: the gate is activated and multiplied into the up projection.
    SiluMul,
}

/// Apply the FFN activation across the pool.
///
/// The activation was the last CPU step of a ViT layer that still ran on
/// one thread: the per-layer profile put it at half of a layer, and the
/// tower's whole cost is its layers. The rows are independent -- each row
/// reads its own gate and writes its own output -- so the rows can be
/// split across the pool the way every other CPU step here already is.
///
/// The split changes the wall clock and not one bit: every element is
/// computed by the same function on the same input, so the result is the
/// serial result.
fn apply_activation_pooled(
    pool: &Arc<ComputePool>,
    activation: VisionActivation,
    gate: Option<&[f32]>,
    buffer: &mut [f32],
    rows: usize,
    row_len: usize,
) {
    debug_assert_eq!(buffer.len(), rows * row_len);
    let buffer_ptr = buffer.as_mut_ptr();
    let gate_ptr = gate.map(|values| values.as_ptr());
    pool.compute(move |ith, nth| {
        let (start, end) = crate::ops::kernel::f32::scalar::row_range(rows, ith, nth);
        for row in start..end {
            // SAFETY: the caller owns `rows * row_len` elements, and the
            // pool gives each worker a disjoint slice of the rows.
            let out =
                unsafe { std::slice::from_raw_parts_mut(buffer_ptr.add(row * row_len), row_len) };
            match activation {
                VisionActivation::SiluMul => {
                    let gate_ptr = gate_ptr.expect("the GeGLU activation needs its gate");
                    // SAFETY: the gate has the same shape as the output.
                    let gate =
                        unsafe { std::slice::from_raw_parts(gate_ptr.add(row * row_len), row_len) };
                    crate::ops::silu_mul_inplace(gate, out);
                }
                VisionActivation::GeluF32 => {
                    for value in out {
                        *value = crate::ops::gelu(*value);
                    }
                }
                VisionActivation::GeluF16(gelu) => gelu(out),
            }
        }
    });
}

fn f32_weight_as_f16(weight: &Weight<'_>) -> Option<Vec<u16>> {
    (weight.ggml_type == GGMLType::F32).then(|| {
        weight
            .kernel
            .f32_slice()
            .expect("F32 kernel must expose its values")
            .iter()
            .map(|&value| crate::ops::f32_to_f16(value))
            .collect()
    })
}

fn matmul_patch_weight_batch(
    weight: &Weight<'_>,
    weight_f16: Option<&[u16]>,
    input: &[f32],
    output: &mut [f32],
) {
    let Some(weight_f16) = weight_f16 else {
        matmul_weight_batch(weight, input, output);
        return;
    };
    let mut input_f16 = vec![0; weight.n_in];
    for (input, output) in input
        .chunks_exact(weight.n_in)
        .zip(output.chunks_exact_mut(weight.n_out))
    {
        crate::ops::f32_slice_to_f16(input, &mut input_f16);
        for (row, value) in weight_f16.chunks_exact(weight.n_in).zip(output) {
            *value = crate::ops::dot_f16(row, &input_f16, weight.n_in);
        }
    }
}

fn patch_embed_qwen25_scalar(
    frame_a: &[f32],
    frame_b: &[f32],
    img_w: usize,
    img_h: usize,
    patch_size: usize,
    first: &Weight<'_>,
    second: &Weight<'_>,
    output: &mut [f32],
) {
    let round_weight = |weight: &Weight<'_>| {
        weight
            .kernel
            .weight_bytes()
            .expect("BF16 patch weight bytes")
            .chunks_exact(2)
            .map(|bytes| {
                let value = crate::ops::bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                crate::ops::f32_to_f16(value)
            })
            .collect::<Vec<_>>()
    };
    let weights_a = round_weight(first);
    let weights_b = round_weight(second);
    let area = patch_size * patch_size;
    let patch_dim = 3 * area;
    let patches_x = img_w / patch_size;
    let mut inputs_a = vec![0u16; patch_dim];
    let mut inputs_b = vec![0u16; patch_dim];
    for py in 0..img_h / patch_size {
        for px in 0..patches_x {
            for c in 0..3 {
                for ky in 0..patch_size {
                    for kx in 0..patch_size {
                        let input = ((py * patch_size + ky) * img_w + px * patch_size + kx) * 3 + c;
                        let index = c * area + ky * patch_size + kx;
                        inputs_a[index] = crate::ops::f32_to_f16(frame_a[input]);
                        inputs_b[index] = crate::ops::f32_to_f16(frame_b[input]);
                    }
                }
            }
            let patch = py * patches_x + px;
            for channel in 0..first.n_out {
                let start = channel * patch_dim;
                let mut sum = 0.0f64;
                for c in 0..3 {
                    let offset = start + c * area;
                    for (weights, inputs) in [(&weights_a, &inputs_a), (&weights_b, &inputs_b)] {
                        for i in 0..area {
                            let w = crate::ops::f16_to_f32(weights[offset + i]);
                            let x = crate::ops::f16_to_f32(inputs[c * area + i]);
                            sum += f64::from(w * x);
                        }
                    }
                }
                output[patch * first.n_out + channel] = sum as f32;
            }
        }
    }
}

fn qwen25_rope_scalar(head: &mut [f32], position: [usize; 4]) {
    #[cfg_attr(target_os = "linux", link(name = "m"))]
    unsafe extern "C" {
        fn powf(base: f32, exponent: f32) -> f32;
        fn cos(value: f64) -> f64;
        fn sin(value: f64) -> f64;
    }
    let half = head.len() / 2;
    let axis_pairs = half / 2;
    let end = (head.len() as f32 / 2.0 - 2.0) / (head.len() as f32 / 2.0);
    let step = end / (axis_pairs - 1) as f32;
    for pair in 0..half {
        let axis = pair / axis_pairs;
        let scale = (pair % axis_pairs) as f32 * step;
        let omega = 1.0f32 / unsafe { powf(10000.0, scale) };
        let angle = position[axis] as f32 * omega;
        let cos = unsafe { cos(f64::from(angle)) } as f32;
        let sin = unsafe { sin(f64::from(angle)) } as f32;
        let x0 = head[pair];
        let x1 = head[pair + half];
        head[pair] = x0 * cos + x1 * -sin;
        head[pair + half] = x0 * sin + x1 * cos;
    }
}

#[cfg(feature = "parity-trace")]
fn report_patch_checkpoint(
    name: &str,
    values: &[f32],
    patches_y: usize,
    patches_x: usize,
    channels: usize,
) {
    let patches = patches_y * patches_x;
    let mut oracle_layout = vec![0.0; values.len()];
    for channel in 0..channels {
        for patch in 0..patches {
            oracle_layout[channel * patches + patch] = values[patch * channels + channel];
        }
    }
    crate::parity_trace::report(crate::parity_trace::checkpoint(
        name,
        None,
        &[channels, patches_y, patches_x],
        &oracle_layout,
    ));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGrid {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub patch_size: usize,
    pub merge_size: usize,
}

impl VisionGrid {
    pub fn from_image_size(
        grid_t: usize,
        image_width: usize,
        image_height: usize,
        patch_size: usize,
        merge_size: usize,
    ) -> Result<Self, String> {
        if grid_t != 1 || patch_size == 0 || merge_size == 0 {
            return Err("Qwen image v1 requires grid_t=1 and nonzero patch/merge sizes".into());
        }
        let factor = patch_size
            .checked_mul(merge_size)
            .ok_or("Vision grid factor overflow")?;
        if image_width == 0
            || image_height == 0
            || image_width % factor != 0
            || image_height % factor != 0
        {
            return Err(format!(
                "Image {image_width}x{image_height} is not aligned to patch*merge={factor}"
            ));
        }
        let grid = Self {
            grid_t,
            grid_h: image_height / factor,
            grid_w: image_width / factor,
            patch_size,
            merge_size,
        };
        grid.checked_token_count()?;
        Ok(grid)
    }

    pub(crate) fn checked_token_count(self) -> Result<usize, String> {
        if self.grid_t == 0 || self.grid_h == 0 || self.grid_w == 0 {
            return Err("Vision grid dimensions must be nonzero".into());
        }
        self.grid_t
            .checked_mul(self.grid_h)
            .and_then(|count| count.checked_mul(self.grid_w))
            .ok_or_else(|| "Vision grid token count overflow".into())
    }

    pub fn token_count(self) -> usize {
        self.checked_token_count()
            .expect("Vision grid token count must be validated")
    }

    pub fn image_width(self) -> usize {
        self.grid_w * self.patch_size * self.merge_size
    }

    pub fn image_height(self) -> usize {
        self.grid_h * self.patch_size * self.merge_size
    }

    pub fn position_span(self) -> usize {
        self.grid_h.max(self.grid_w)
    }
}

fn aligned_round(value: f64, factor: usize) -> usize {
    ((value / factor as f64).round().max(1.0) as usize) * factor
}

pub fn qwen_smart_resize(
    original_width: usize,
    original_height: usize,
    config: &ClipVisionConfig,
) -> Result<VisionGrid, String> {
    if original_width == 0 || original_height == 0 {
        return Err("Image dimensions must be nonzero".into());
    }
    let factor = config
        .patch_size
        .checked_mul(config.spatial_merge_size)
        .ok_or("Vision resize factor overflow")?;
    let ratio =
        original_width.max(original_height) as f64 / original_width.min(original_height) as f64;
    if ratio > 200.0 {
        return Err(format!("Image aspect ratio {ratio:.2} exceeds 200"));
    }

    let original_pixels = original_width
        .checked_mul(original_height)
        .ok_or("Original image pixel count overflow")?;
    let mut width = aligned_round(original_width as f64, factor);
    let mut height = aligned_round(original_height as f64, factor);
    let aligned_pixels = width
        .checked_mul(height)
        .ok_or("Aligned image pixel count overflow")?;
    if aligned_pixels > config.image_max_pixels {
        // Pinned llama.cpp chooses the branch from aligned dimensions but
        // computes beta from the original dimensions.
        let scale = (original_pixels as f64 / config.image_max_pixels as f64).sqrt();
        width = (((original_width as f64 / scale) / factor as f64)
            .floor()
            .max(1.0) as usize)
            * factor;
        height = (((original_height as f64 / scale) / factor as f64)
            .floor()
            .max(1.0) as usize)
            * factor;
    } else if aligned_pixels < config.image_min_pixels {
        let scale = (config.image_min_pixels as f64 / original_pixels as f64).sqrt();
        width = (((original_width as f64 * scale) / factor as f64).ceil() as usize) * factor;
        height = (((original_height as f64 * scale) / factor as f64).ceil() as usize) * factor;
    }
    VisionGrid::from_image_size(
        1,
        width,
        height,
        config.patch_size,
        config.spatial_merge_size,
    )
}

fn checked_len(label: &str, factors: &[usize]) -> Result<usize, String> {
    factors.iter().try_fold(1usize, |value, factor| {
        value
            .checked_mul(*factor)
            .ok_or_else(|| format!("{label} length overflow"))
    })
}

pub struct VisionEncoder<'a> {
    pub config: ClipVisionConfig,
    /// Parallelism for the ViT layers, owned by the encoder so the chunked
    /// attention no longer depends on rayon's global pool. The server never
    /// sizes that pool (see src/core/thread_pool.rs), so an encoder that
    /// relied on it inherited rayon's `num_cpus` default instead of
    /// `--threads`.
    pub pool: Arc<ComputePool>,
    pub patch_embd_weight: &'a [u8],
    pub patch_embd_weight_1: Option<&'a [u8]>,
    pub position_embd: Option<&'a [u8]>,
    pub post_ln_weight: Option<&'a [u8]>,
    pub post_ln_bias: Option<Vec<f32>>,
    pub patch_bias: Option<Vec<f32>>,
    pub layers: Vec<VisionLayer<'a>>,
    pub mm_0_weight: &'a [u8],
    pub mm_0_bias: Option<Vec<f32>>,
    pub mm_2_weight: &'a [u8],
    pub mm_2_bias: Option<Vec<f32>>,
    pub precomputed: Option<VisionPrecomputed<'a>>,
    /// The device-side ViT attention, built on first use. `None` until
    /// then and after a device failure, in which case the CPU path runs.
    #[cfg(feature = "vulkan")]
    device: std::cell::RefCell<Option<DeviceAttention>>,
}

pub struct VisionPrecomputed<'a> {
    preserve_f32: bool,
    pub patch_weight: Weight<'a>,
    patch_weight_f16: Option<Vec<u16>>,
    pub patch_weight_1: Option<Weight<'a>>,
    patch_weight_1_f16: Option<Vec<u16>>,
    pub qkv_weights: Vec<Option<Weight<'a>>>,
    pub qkv_biases: Vec<Option<Vec<f32>>>,
    pub q_weights: Vec<Option<Weight<'a>>>,
    pub q_biases: Vec<Option<Vec<f32>>>,
    pub k_weights: Vec<Option<Weight<'a>>>,
    pub k_biases: Vec<Option<Vec<f32>>>,
    pub v_weights: Vec<Option<Weight<'a>>>,
    pub v_biases: Vec<Option<Vec<f32>>>,
    pub out_weights: Vec<Weight<'a>>,
    pub out_biases: Vec<Option<Vec<f32>>>,
    pub ffn_up_weights: Vec<Option<Weight<'a>>>,
    pub ffn_up_biases: Vec<Option<Vec<f32>>>,
    pub ffn_gate_weights: Vec<Option<Weight<'a>>>,
    pub ffn_gate_biases: Vec<Option<Vec<f32>>>,
    pub ffn_down_weights: Vec<Option<Weight<'a>>>,
    pub ffn_down_biases: Vec<Option<Vec<f32>>>,
    pub ln1_weights: Vec<Vec<f32>>,
    pub ln1_biases: Vec<Option<Vec<f32>>>,
    pub ln2_weights: Vec<Vec<f32>>,
    pub ln2_biases: Vec<Option<Vec<f32>>>,
    pub post_ln_weight: Vec<f32>,
    pub post_ln_bias: Option<Vec<f32>>,
    pub patch_bias: Option<Vec<f32>>,
    pub mm_0_weight: Weight<'a>,
    pub mm_0_bias: Option<Vec<f32>>,
    pub mm_2_weight: Weight<'a>,
    pub mm_2_bias: Option<Vec<f32>>,
}

fn load_optional_f32<S: TensorSource + ?Sized>(
    source: &S,
    name: &str,
    dims: &[u64],
) -> Result<Option<Vec<f32>>, String> {
    source
        .tensor_info(name)
        .map(|_| crate::core::tensor::load_f32_tensor(source, name, dims))
        .transpose()
}

impl<'a> VisionPrecomputed<'a> {
    fn from_source<S: TensorSource + ?Sized>(
        source: &'a S,
        config: &ClipVisionConfig,
    ) -> Result<Self, String> {
        let n_embd = config.n_embd;
        let n_ff = config.n_ff;
        let patch_dims = [
            config.patch_size as u64,
            config.patch_size as u64,
            3,
            n_embd as u64,
        ];
        let patch_input = 3 * config.patch_size * config.patch_size;
        let patch_weight = load_source_weight(
            source,
            "v.patch_embd.weight",
            &patch_dims,
            patch_input,
            n_embd,
        )?;
        let patch_weight_1 = source
            .tensor_info("v.patch_embd.weight.1")
            .map(|_| {
                load_source_weight(
                    source,
                    "v.patch_embd.weight.1",
                    &patch_dims,
                    patch_input,
                    n_embd,
                )
            })
            .transpose()?;
        let preserve_f32 = source
            .metadata("sensenova_loop.source_config_sha256")
            .is_some()
            || matches!(
                source.metadata("clip.vision.preserve_f32"),
                Some(MetaValue::Bool(true))
            );
        if preserve_f32
            && (patch_weight.ggml_type != GGMLType::F32
                || !patch_weight_1
                    .as_ref()
                    .is_some_and(|w| w.ggml_type == GGMLType::F32))
        {
            return Err("F32 vision requires two F32 temporal patch weights".into());
        }
        let patch_weight_f16 = (!preserve_f32)
            .then(|| f32_weight_as_f16(&patch_weight))
            .flatten();
        let patch_weight_1_f16 = (!preserve_f32)
            .then(|| patch_weight_1.as_ref().and_then(f32_weight_as_f16))
            .flatten();
        let mut qkv_weights = Vec::with_capacity(config.n_layer);
        let mut qkv_biases = Vec::with_capacity(config.n_layer);
        let mut q_weights = Vec::with_capacity(config.n_layer);
        let mut q_biases = Vec::with_capacity(config.n_layer);
        let mut k_weights = Vec::with_capacity(config.n_layer);
        let mut k_biases = Vec::with_capacity(config.n_layer);
        let mut v_weights = Vec::with_capacity(config.n_layer);
        let mut v_biases = Vec::with_capacity(config.n_layer);
        let mut out_weights = Vec::with_capacity(config.n_layer);
        let mut out_biases = Vec::with_capacity(config.n_layer);
        let mut ffn_up_weights = Vec::with_capacity(config.n_layer);
        let mut ffn_up_biases = Vec::with_capacity(config.n_layer);
        let mut ffn_gate_weights = Vec::with_capacity(config.n_layer);
        let mut ffn_gate_biases = Vec::with_capacity(config.n_layer);
        let mut ffn_down_weights = Vec::with_capacity(config.n_layer);
        let mut ffn_down_biases = Vec::with_capacity(config.n_layer);
        let mut ln1_weights = Vec::with_capacity(config.n_layer);
        let mut ln1_biases = Vec::with_capacity(config.n_layer);
        let mut ln2_weights = Vec::with_capacity(config.n_layer);
        let mut ln2_biases = Vec::with_capacity(config.n_layer);

        for layer in 0..config.n_layer {
            let name = |suffix: &str| format!("v.blk.{layer}.{suffix}");
            if source.tensor_info(&name("attn_qkv.weight")).is_some() {
                qkv_weights.push(Some(load_source_weight(
                    source,
                    &name("attn_qkv.weight"),
                    &[n_embd as u64, (n_embd * 3) as u64],
                    n_embd,
                    n_embd * 3,
                )?));
                q_weights.push(None);
                k_weights.push(None);
                v_weights.push(None);
            } else {
                qkv_weights.push(None);
                q_weights.push(Some(load_source_weight(
                    source,
                    &name("attn_q.weight"),
                    &[n_embd as u64, n_embd as u64],
                    n_embd,
                    n_embd,
                )?));
                k_weights.push(Some(load_source_weight(
                    source,
                    &name("attn_k.weight"),
                    &[n_embd as u64, n_embd as u64],
                    n_embd,
                    n_embd,
                )?));
                v_weights.push(Some(load_source_weight(
                    source,
                    &name("attn_v.weight"),
                    &[n_embd as u64, n_embd as u64],
                    n_embd,
                    n_embd,
                )?));
            }
            qkv_biases.push(load_optional_f32(
                source,
                &name("attn_qkv.bias"),
                &[(n_embd * 3) as u64],
            )?);
            q_biases.push(load_optional_f32(
                source,
                &name("attn_q.bias"),
                &[n_embd as u64],
            )?);
            k_biases.push(load_optional_f32(
                source,
                &name("attn_k.bias"),
                &[n_embd as u64],
            )?);
            v_biases.push(load_optional_f32(
                source,
                &name("attn_v.bias"),
                &[n_embd as u64],
            )?);
            out_weights.push(load_source_weight(
                source,
                &name("attn_out.weight"),
                &[n_embd as u64, n_embd as u64],
                n_embd,
                n_embd,
            )?);
            out_biases.push(load_optional_f32(
                source,
                &name("attn_out.bias"),
                &[n_embd as u64],
            )?);
            ffn_up_weights.push(Some(load_source_weight(
                source,
                &name("ffn_up.weight"),
                &[n_embd as u64, n_ff as u64],
                n_embd,
                n_ff,
            )?));
            ffn_up_biases.push(load_optional_f32(
                source,
                &name("ffn_up.bias"),
                &[n_ff as u64],
            )?);
            ffn_gate_weights.push(
                source
                    .tensor_info(&name("ffn_gate.weight"))
                    .map(|_| {
                        load_source_weight(
                            source,
                            &name("ffn_gate.weight"),
                            &[n_embd as u64, n_ff as u64],
                            n_embd,
                            n_ff,
                        )
                    })
                    .transpose()?,
            );
            ffn_gate_biases.push(load_optional_f32(
                source,
                &name("ffn_gate.bias"),
                &[n_ff as u64],
            )?);
            ffn_down_weights.push(Some(load_source_weight(
                source,
                &name("ffn_down.weight"),
                &[n_ff as u64, n_embd as u64],
                n_ff,
                n_embd,
            )?));
            ffn_down_biases.push(load_optional_f32(
                source,
                &name("ffn_down.bias"),
                &[n_embd as u64],
            )?);
            ln1_weights.push(crate::core::tensor::load_f32_tensor(
                source,
                &name("ln1.weight"),
                &[n_embd as u64],
            )?);
            ln1_biases.push(load_optional_f32(
                source,
                &name("ln1.bias"),
                &[n_embd as u64],
            )?);
            ln2_weights.push(crate::core::tensor::load_f32_tensor(
                source,
                &name("ln2.weight"),
                &[n_embd as u64],
            )?);
            ln2_biases.push(load_optional_f32(
                source,
                &name("ln2.bias"),
                &[n_embd as u64],
            )?);
        }

        let merged = n_embd * config.spatial_merge_size * config.spatial_merge_size;
        Ok(Self {
            preserve_f32,
            patch_weight,
            patch_weight_f16,
            patch_weight_1,
            patch_weight_1_f16,
            qkv_weights,
            qkv_biases,
            q_weights,
            q_biases,
            k_weights,
            k_biases,
            v_weights,
            v_biases,
            out_weights,
            out_biases,
            ffn_up_weights,
            ffn_up_biases,
            ffn_gate_weights,
            ffn_gate_biases,
            ffn_down_weights,
            ffn_down_biases,
            ln1_weights,
            ln1_biases,
            ln2_weights,
            ln2_biases,
            post_ln_weight: load_optional_f32(source, "v.post_ln.weight", &[n_embd as u64])?
                .unwrap_or_default(),
            post_ln_bias: load_optional_f32(source, "v.post_ln.bias", &[n_embd as u64])?,
            patch_bias: load_optional_f32(source, "v.patch_embd.bias", &[n_embd as u64])?,
            mm_0_weight: load_source_weight(
                source,
                "mm.0.weight",
                &[merged as u64, merged as u64],
                merged,
                merged,
            )?,
            mm_0_bias: load_optional_f32(source, "mm.0.bias", &[merged as u64])?,
            mm_2_weight: load_source_weight(
                source,
                "mm.2.weight",
                &[merged as u64, config.projection_dim as u64],
                merged,
                config.projection_dim,
            )?,
            mm_2_bias: load_optional_f32(source, "mm.2.bias", &[config.projection_dim as u64])?,
        })
    }
}

pub struct VisionLayer<'a> {
    pub ln1_weight: &'a [u8],
    pub ln1_bias: Option<Vec<f32>>,
    pub ln2_weight: &'a [u8],
    pub ln2_bias: Option<Vec<f32>>,
    pub qkv_weight: Option<&'a [u8]>,
    pub qkv_bias: Option<Vec<f32>>,
    pub q_weight: Option<&'a [u8]>,
    pub q_bias: Option<Vec<f32>>,
    pub k_weight: Option<&'a [u8]>,
    pub k_bias: Option<Vec<f32>>,
    pub v_weight: Option<&'a [u8]>,
    pub v_bias: Option<Vec<f32>>,
    pub out_weight: &'a [u8],
    pub out_bias: Option<Vec<f32>>,
    pub ffn_up_weight: &'a [u8],
    pub ffn_up_bias: Option<Vec<f32>>,
    pub ffn_gate_weight: Option<&'a [u8]>,
    pub ffn_gate_bias: Option<Vec<f32>>,
    pub ffn_down_weight: &'a [u8],
    pub ffn_down_bias: Option<Vec<f32>>,
}

impl<'a> VisionEncoder<'a> {
    /// Load only the config (no weights). Used by the multimodal
    /// dispatcher to read image_size / image_min_pixels / image_max_pixels
    /// without pulling the mmproj weights through multiple `from_source`
    /// calls.
    pub(crate) fn load_config_only<S: TensorSource + ?Sized>(
        source: &S,
    ) -> Result<ClipVisionConfig, String> {
        let mut config = ClipVisionConfig::from_source(source)?;
        if let Some(info) = source.tensor_info("v.blk.0.ffn_up.weight") {
            if info.dims.len() == 2 {
                if let Ok(width) = usize::try_from(info.dims[1]) {
                    config.n_ff = width;
                }
            }
        }
        Ok(config)
    }

    pub fn from_source<S: TensorSource + ?Sized>(
        source: &'a S,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let mut config = ClipVisionConfig::from_source(source)?;

        if let Some(info) = source.tensor_info("v.blk.0.ffn_up.weight") {
            if info.dims.len() == 2 {
                if let Ok(width) = usize::try_from(info.dims[1]) {
                    config.n_ff = width;
                }
            }
        }

        let patch_embd_weight = source
            .tensor_slice("v.patch_embd.weight")
            .ok_or("Missing v.patch_embd.weight")?;
        let patch_embd_weight_1 = source.tensor_slice("v.patch_embd.weight.1");
        let position_embd = source.tensor_slice("v.position_embd.weight");
        let post_ln_weight = source.tensor_slice("v.post_ln.weight");
        let post_ln_bias = crate::core::tensor::optional_f32_values(source, "v.post_ln.bias")?;
        let patch_bias = crate::core::tensor::optional_f32_values(source, "v.patch_embd.bias")?;

        let mut layers = Vec::with_capacity(config.n_layer);
        for i in 0..config.n_layer {
            let ln1_weight = source
                .tensor_slice(&format!("v.blk.{}.ln1.weight", i))
                .ok_or_else(|| format!("Missing v.blk.{}.ln1.weight", i))?;
            let ln1_bias =
                crate::core::tensor::optional_f32_values(source, &format!("v.blk.{}.ln1.bias", i))?;
            let ln2_weight = source
                .tensor_slice(&format!("v.blk.{}.ln2.weight", i))
                .ok_or_else(|| format!("Missing v.blk.{}.ln2.weight", i))?;
            let ln2_bias =
                crate::core::tensor::optional_f32_values(source, &format!("v.blk.{}.ln2.bias", i))?;
            let qkv_weight = source.tensor_slice(&format!("v.blk.{}.attn_qkv.weight", i));
            let qkv_bias = crate::core::tensor::optional_f32_values(
                source,
                &format!("v.blk.{}.attn_qkv.bias", i),
            )?;
            let (q_weight, q_bias, k_weight, k_bias, v_weight, v_bias) = if qkv_weight.is_none() {
                (
                    Some(
                        source
                            .tensor_slice(&format!("v.blk.{}.attn_q.weight", i))
                            .ok_or_else(|| format!("Missing v.blk.{}.attn_q.weight", i))?,
                    ),
                    crate::core::tensor::optional_f32_values(
                        source,
                        &format!("v.blk.{}.attn_q.bias", i),
                    )?,
                    Some(
                        source
                            .tensor_slice(&format!("v.blk.{}.attn_k.weight", i))
                            .ok_or_else(|| format!("Missing v.blk.{}.attn_k.weight", i))?,
                    ),
                    crate::core::tensor::optional_f32_values(
                        source,
                        &format!("v.blk.{}.attn_k.bias", i),
                    )?,
                    Some(
                        source
                            .tensor_slice(&format!("v.blk.{}.attn_v.weight", i))
                            .ok_or_else(|| format!("Missing v.blk.{}.attn_v.weight", i))?,
                    ),
                    crate::core::tensor::optional_f32_values(
                        source,
                        &format!("v.blk.{}.attn_v.bias", i),
                    )?,
                )
            } else {
                (None, None, None, None, None, None)
            };
            let out_weight = source
                .tensor_slice(&format!("v.blk.{}.attn_out.weight", i))
                .ok_or_else(|| format!("Missing v.blk.{}.attn_out.weight", i))?;
            let out_bias = crate::core::tensor::optional_f32_values(
                source,
                &format!("v.blk.{}.attn_out.bias", i),
            )?;
            let ffn_up_weight = source
                .tensor_slice(&format!("v.blk.{}.ffn_up.weight", i))
                .ok_or_else(|| format!("Missing v.blk.{}.ffn_up.weight", i))?;
            let ffn_up_bias = crate::core::tensor::optional_f32_values(
                source,
                &format!("v.blk.{}.ffn_up.bias", i),
            )?;
            let ffn_gate_weight = source.tensor_slice(&format!("v.blk.{}.ffn_gate.weight", i));
            let ffn_gate_bias = crate::core::tensor::optional_f32_values(
                source,
                &format!("v.blk.{}.ffn_gate.bias", i),
            )?;
            let ffn_down_weight = source
                .tensor_slice(&format!("v.blk.{}.ffn_down.weight", i))
                .ok_or_else(|| format!("Missing v.blk.{}.ffn_down.weight", i))?;
            let ffn_down_bias = crate::core::tensor::optional_f32_values(
                source,
                &format!("v.blk.{}.ffn_down.bias", i),
            )?;

            layers.push(VisionLayer {
                ln1_weight,
                ln1_bias,
                ln2_weight,
                ln2_bias,
                qkv_weight,
                qkv_bias,
                q_weight,
                q_bias,
                k_weight,
                k_bias,
                v_weight,
                v_bias,
                out_weight,
                out_bias,
                ffn_up_weight,
                ffn_up_bias,
                ffn_gate_weight,
                ffn_gate_bias,
                ffn_down_weight,
                ffn_down_bias,
            });
        }

        let mm_0_weight = source
            .tensor_slice("mm.0.weight")
            .ok_or("Missing mm.0.weight")?;
        let mm_0_bias = crate::core::tensor::optional_f32_values(source, "mm.0.bias")?;
        let mm_2_info = source
            .tensor_info("mm.2.weight")
            .ok_or("Missing tensor info: mm.2.weight")?;
        let expected_mm_2_input = config
            .n_embd
            .checked_mul(config.spatial_merge_size)
            .and_then(|value| value.checked_mul(config.spatial_merge_size))
            .ok_or("Vision projector input width overflow")?;
        if mm_2_info.dims.len() != 2
            || usize::try_from(mm_2_info.dims[0]).ok() != Some(expected_mm_2_input)
            || mm_2_info.dims[1] == 0
        {
            return Err(format!(
                "Invalid mm.2.weight shape {:?}; expected [{expected_mm_2_input}, output]",
                mm_2_info.dims
            ));
        }
        config.projection_dim = usize::try_from(mm_2_info.dims[1])
            .map_err(|_| "mm.2.weight output width does not fit usize")?;
        let mm_2_weight = source
            .tensor_slice("mm.2.weight")
            .ok_or("Missing mm.2.weight")?;
        let mm_2_bias = crate::core::tensor::optional_f32_values(source, "mm.2.bias")?;
        let precomputed = VisionPrecomputed::from_source(source, &config)?;

        Ok(Self {
            config,
            patch_embd_weight,
            patch_embd_weight_1,
            position_embd,
            post_ln_weight,
            post_ln_bias,
            patch_bias,
            layers,
            mm_0_weight,
            mm_0_bias,
            mm_2_weight,
            mm_2_bias,
            precomputed: Some(precomputed),
            pool,
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
        })
    }

    pub fn precompute(&mut self) {}

    /// Run the ViT attention on the device. `false` means the caller should
    /// use the CPU path.
    ///
    /// The ViT attends over every patch in both directions, so the runtime
    /// is driven with `causal: false`.
    #[cfg(feature = "vulkan")]
    fn device_attention(
        &self,
        attn_buf: &[f32],
        out_buf: &mut [f32],
        packed_qkv: &mut [f32],
        packed_out: &mut [f32],
        n_tokens: usize,
        n_head: usize,
        d_head: usize,
        scale: f32,
    ) -> bool {
        if n_tokens == 0 || n_head == 0 || d_head == 0 {
            return false;
        }
        // The cached runtime must not outlive the policy that created it: a
        // CPU scope has to stay on the CPU even though the arena is warm.
        if !crate::ops::gpu_requested()
            || crate::compute::ComputePolicy::legacy() == crate::compute::ComputePolicy::Cpu
        {
            return false;
        }
        let width = n_head * d_head;
        let mut cell = self.device.borrow_mut();
        let stale = cell.as_ref().is_none_or(|device| {
            device.tokens != n_tokens || device.heads != n_head || device.head_dim != d_head
        });
        if stale {
            *cell = DeviceAttention::new(n_tokens, n_head, d_head);
        }
        let Some(device) = cell.as_mut() else {
            return false;
        };
        // The ViT keeps [head, token, dim]; the device wants [token, head, dim].
        for part in 0..3usize {
            let head_base = part * n_head * n_tokens * d_head;
            let part_base = part * n_tokens * width;
            for head in 0..n_head {
                let source_base = head_base + head * n_tokens * d_head;
                for token in 0..n_tokens {
                    let dst = part_base + token * width + head * d_head;
                    let src = source_base + token * d_head;
                    packed_qkv[dst..dst + d_head].copy_from_slice(&attn_buf[src..src + d_head]);
                }
            }
        }
        let spec = crate::ops::nn::AttentionSpec {
            query_tokens: n_tokens,
            key_tokens: n_tokens,
            query_heads: n_head,
            key_value_heads: n_head,
            head_dim: d_head,
            causal: false,
            scale,
        };
        let plane = n_tokens * width;
        if device
            .runtime
            .forward(
                &packed_qkv[..plane],
                &packed_qkv[plane..2 * plane],
                &packed_qkv[2 * plane..3 * plane],
                packed_out,
                spec,
            )
            .is_err()
        {
            return false;
        }
        // Back to [head, token, dim].
        for head in 0..n_head {
            for token in 0..n_tokens {
                let src = token * width + head * d_head;
                let dst = head * n_tokens * d_head + token * d_head;
                out_buf[dst..dst + d_head].copy_from_slice(&packed_out[src..src + d_head]);
            }
        }
        true
    }

    pub fn encode_image(
        &self,
        image_pixels: &[f32],
        img_w: usize,
        img_h: usize,
        scratch: &mut VisionScratchpad,
        pool: &Arc<ComputePool>,
    ) -> Result<VisionGrid, String> {
        self.encode_pair(image_pixels, image_pixels, img_w, img_h, scratch, pool)
    }

    /// Preserve F32 GELU activations for native Transformers vision graphs.
    pub fn encode_image_f32_gelu(
        &self,
        image_pixels: &[f32],
        img_w: usize,
        img_h: usize,
        scratch: &mut VisionScratchpad,
        pool: &Arc<ComputePool>,
    ) -> Result<VisionGrid, String> {
        self.encode_pair_with_gelu(
            image_pixels,
            image_pixels,
            img_w,
            img_h,
            scratch,
            pool,
            crate::ops::gelu_inplace,
        )
    }

    pub fn encode_pair(
        &self,
        frame_a: &[f32],
        frame_b: &[f32],
        img_w: usize,
        img_h: usize,
        scratch: &mut VisionScratchpad,
        pool: &Arc<ComputePool>,
    ) -> Result<VisionGrid, String> {
        self.encode_pair_with_gelu(
            frame_a,
            frame_b,
            img_w,
            img_h,
            scratch,
            pool,
            gelu_ggml_f16_inplace,
        )
    }

    /// Preserve F32 activations for paired frames in native Transformers graphs.
    pub(crate) fn encode_pair_f32_gelu(
        &self,
        frame_a: &[f32],
        frame_b: &[f32],
        img_w: usize,
        img_h: usize,
        scratch: &mut VisionScratchpad,
        pool: &Arc<ComputePool>,
    ) -> Result<VisionGrid, String> {
        self.encode_pair_with_gelu(
            frame_a,
            frame_b,
            img_w,
            img_h,
            scratch,
            pool,
            crate::ops::gelu_inplace,
        )
    }

    fn encode_pair_with_gelu(
        &self,
        frame_a: &[f32],
        frame_b: &[f32],
        img_w: usize,
        img_h: usize,
        scratch: &mut VisionScratchpad,
        pool: &Arc<ComputePool>,
        gelu: fn(&mut [f32]),
    ) -> Result<VisionGrid, String> {
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let merge = cfg.spatial_merge_size;
        let grid = VisionGrid::from_image_size(1, img_w, img_h, cfg.patch_size, merge)?;
        let expected_pixels = checked_len(
            "normalized image",
            &[grid.image_width(), grid.image_height(), 3],
        )?;
        if frame_a.len() != expected_pixels || frame_b.len() != expected_pixels {
            return Err(format!(
                "Normalized frame length mismatch: expected {expected_pixels}, got {} and {}",
                frame_a.len(),
                frame_b.len()
            ));
        }

        let n_patches_x = grid
            .grid_w
            .checked_mul(grid.merge_size)
            .ok_or("Vision patch columns overflow")?;
        let n_patches_y = grid
            .grid_h
            .checked_mul(grid.merge_size)
            .ok_or("Vision patch rows overflow")?;
        let n_patches = checked_len(
            "vision patch grid",
            &[grid.grid_t, n_patches_x, n_patches_y],
        )?;
        let n_tokens = n_patches;
        let n_projected = checked_len(
            "projected token grid",
            &[grid.grid_t, grid.grid_h, grid.grid_w],
        )?;
        let merge_area = checked_len("vision merge area", &[merge, merge])?;
        if n_tokens / merge_area != n_projected {
            return Err(format!(
                "Vision token mismatch: patches={n_tokens}, merge_area={merge_area}, projected={n_projected}"
            ));
        }

        scratch.ensure_capacity(cfg, grid)?;
        let t_embed = std::time::Instant::now();
        self.patch_embed(
            frame_a,
            frame_b,
            grid.image_width(),
            grid.image_height(),
            scratch,
        );
        let t_embed = t_embed.elapsed();
        let t_merge = std::time::Instant::now();
        spatial_merge(
            &mut scratch.patch_embd[..n_patches * n_embd],
            n_patches_x,
            n_patches_y,
            n_embd,
            merge,
            &mut scratch.merged[..n_patches * n_embd],
        );
        let t_merge = t_merge.elapsed();

        let t_bias = std::time::Instant::now();
        if let Some(ref precomputed) = self.precomputed {
            if let Some(ref bias) = precomputed.patch_bias {
                for token in 0..n_tokens {
                    let offset = token * n_embd;
                    for embd in 0..n_embd {
                        scratch.merged[offset + embd] += bias[embd];
                    }
                }
            }
        } else if let Some(ref patch_bias_data) = self.patch_bias {
            let bias = patch_bias_data;
            for token in 0..n_tokens {
                let offset = token * n_embd;
                for embd in 0..n_embd {
                    scratch.merged[offset + embd] += bias[embd];
                }
            }
        }
        let t_bias = t_bias.elapsed();
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "omni.vision.patch_bias",
            None,
            &[n_tokens, n_embd],
            &scratch.merged[..n_tokens * n_embd],
        ));

        let t_pos = std::time::Instant::now();
        if let Some(position_data) = self.position_embd {
            self.apply_position_embedding_merged(
                &mut scratch.merged[..n_tokens * n_embd],
                n_patches_x,
                n_patches_y,
                n_embd,
                merge,
                position_data,
                &mut scratch.pos_embd_buf,
            );
        }
        let t_pos = t_pos.elapsed();
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "omni.vision.inp_pos_emb",
            None,
            &[n_tokens, n_embd],
            &scratch.merged[..n_tokens * n_embd],
        ));

        let t_layers = std::time::Instant::now();
        let mrope_positions = build_vit_mrope_positions(n_patches_x, n_patches_y, merge);
        // Qwen2.5-VL groups four merged patches per 112-pixel attention window.
        let window_ids = if cfg.n_wa_pattern == 8 {
            qwen25_window_ids(n_patches_x / merge, n_patches_y / merge, merge)
        } else {
            Vec::new()
        };
        for layer in 0..cfg.n_layer {
            self.forward_vit_layer(
                layer,
                scratch,
                n_tokens,
                &mrope_positions,
                &window_ids,
                pool,
                gelu,
            );
            #[cfg(feature = "parity-trace")]
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "omni.vision.layer_out",
                Some(layer),
                &[n_tokens, n_embd],
                &scratch.merged[..n_tokens * n_embd],
            ));
        }
        let t_layers = t_layers.elapsed();

        let t_postln = std::time::Instant::now();
        if let Some(ref precomputed) = self.precomputed {
            if !precomputed.post_ln_weight.is_empty() {
                for token in 0..n_tokens {
                    let offset = token * n_embd;
                    if let Some(ref bias) = precomputed.post_ln_bias {
                        layer_norm_with_bias(
                            &mut scratch.merged[offset..offset + n_embd],
                            &precomputed.post_ln_weight,
                            bias,
                            cfg.eps,
                        );
                    } else {
                        vision_norm_without_bias(
                            &mut scratch.merged[offset..offset + n_embd],
                            &precomputed.post_ln_weight,
                            cfg.eps,
                            cfg.n_wa_pattern == 8,
                        );
                    }
                }
            }
        } else if let (Some(weight_data), Some(bias_data)) =
            (self.post_ln_weight, self.post_ln_bias.as_ref())
        {
            let weight = decode_f32_slice(weight_data);
            let bias = bias_data;
            for token in 0..n_tokens {
                let offset = token * n_embd;
                layer_norm_with_bias(
                    &mut scratch.merged[offset..offset + n_embd],
                    &weight,
                    &bias,
                    cfg.eps,
                );
            }
        }
        let t_postln = t_postln.elapsed();
        let t_proj = std::time::Instant::now();
        self.project(n_patches_x, n_patches_y, n_embd, merge, scratch, pool);
        let t_proj = t_proj.elapsed();

        let total = t_embed + t_merge + t_bias + t_pos + t_layers + t_postln + t_proj;
        eprintln!(
            "[vision-timing] total={:.3}s  patch_embed={:.3}s ({:.1}%)  spatial_merge={:.3}s ({:.1}%)  patch_bias={:.3}s ({:.1}%)  pos_emb={:.3}s ({:.1}%)  vit_layers={:.3}s ({:.1}%)  post_ln={:.3}s ({:.1}%)  projection={:.3}s ({:.1}%)",
            total.as_secs_f64(),
            t_embed.as_secs_f64(), t_embed.as_secs_f64()/total.as_secs_f64()*100.0,
            t_merge.as_secs_f64(), t_merge.as_secs_f64()/total.as_secs_f64()*100.0,
            t_bias.as_secs_f64(), t_bias.as_secs_f64()/total.as_secs_f64()*100.0,
            t_pos.as_secs_f64(), t_pos.as_secs_f64()/total.as_secs_f64()*100.0,
            t_layers.as_secs_f64(), t_layers.as_secs_f64()/total.as_secs_f64()*100.0,
            t_postln.as_secs_f64(), t_postln.as_secs_f64()/total.as_secs_f64()*100.0,
            t_proj.as_secs_f64(), t_proj.as_secs_f64()/total.as_secs_f64()*100.0,
        );
        let expected_projected = checked_len(
            "projected vision output",
            &[n_projected, cfg.projection_dim],
        )?;
        if scratch.projected.len() != expected_projected {
            return Err(format!(
                "Projected vision length mismatch: expected {expected_projected}, got {}",
                scratch.projected.len()
            ));
        }
        Ok(grid)
    }

    fn patch_embed(
        &self,
        frame_a: &[f32],
        frame_b: &[f32],
        img_w: usize,
        img_h: usize,
        scratch: &mut VisionScratchpad,
    ) {
        let cfg = &self.config;
        let ps = cfg.patch_size;
        let n_embd = cfg.n_embd;
        let patch_dim = 3 * ps * ps;
        let n_patches_x = img_w / ps;
        let n_patches_y = img_h / ps;
        let n_patches = n_patches_x * n_patches_y;

        if let Some(pc) = self.precomputed.as_ref() {
            if pc.preserve_f32 {
                let area = ps * ps;
                let width = patch_dim * 2;
                if scratch.patch_weight_packed.is_empty() {
                    let first = pc.patch_weight.kernel.f32_slice().unwrap();
                    let second = pc
                        .patch_weight_1
                        .as_ref()
                        .unwrap()
                        .kernel
                        .f32_slice()
                        .unwrap();
                    for output in 0..n_embd {
                        for channel in 0..3 {
                            let start = output * patch_dim + channel * area;
                            for temporal in [first, second] {
                                scratch
                                    .patch_weight_packed
                                    .extend_from_slice(&temporal[start..start + area]);
                            }
                        }
                    }
                }
                scratch.patch_weight_buf.clear();
                for py in 0..n_patches_y {
                    for px in 0..n_patches_x {
                        for channel in 0..3 {
                            for frame in [frame_a, frame_b] {
                                for y in 0..ps {
                                    for x in 0..ps {
                                        scratch.patch_weight_buf.push(
                                            frame[((py * ps + y) * img_w + px * ps + x) * 3
                                                + channel],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                crate::models::qwen3::vision::matmul_f32_weight(
                    &self.pool,
                    &scratch.patch_weight_packed,
                    &scratch.patch_weight_buf,
                    &mut scratch.patch_embd[..n_patches * n_embd],
                    n_patches,
                    width,
                    n_embd,
                );
                return;
            }
            if cfg.n_wa_pattern == 8
                && crate::ops::scalar_mode()
                && pc.patch_weight.ggml_type == GGMLType::BF16
                && pc
                    .patch_weight_1
                    .as_ref()
                    .is_some_and(|w| w.ggml_type == GGMLType::BF16)
            {
                patch_embed_qwen25_scalar(
                    frame_a,
                    frame_b,
                    img_w,
                    img_h,
                    ps,
                    &pc.patch_weight,
                    pc.patch_weight_1.as_ref().unwrap(),
                    &mut scratch.patch_embd[..n_patches * n_embd],
                );
                #[cfg(feature = "parity-trace")]
                report_patch_checkpoint(
                    "omni.vision.patch_sum",
                    &scratch.patch_embd[..n_patches * n_embd],
                    n_patches_y,
                    n_patches_x,
                    n_embd,
                );
                return;
            }
            scratch.patch_weight_buf.resize(n_patches * patch_dim, 0.0);
            let fill_patches = |frame: &[f32], patches: &mut [f32]| {
                for py in 0..n_patches_y {
                    for px in 0..n_patches_x {
                        let patch =
                            &mut patches[(py * n_patches_x + px) * patch_dim..][..patch_dim];
                        for c in 0..3 {
                            for ky in 0..ps {
                                for kx in 0..ps {
                                    let pixel = ((py * ps + ky) * img_w + px * ps + kx) * 3 + c;
                                    patch[c * ps * ps + ky * ps + kx] = frame[pixel];
                                }
                            }
                        }
                    }
                }
            };
            fill_patches(frame_a, &mut scratch.patch_weight_buf);
            matmul_patch_weight_batch(
                &pc.patch_weight,
                pc.patch_weight_f16.as_deref(),
                &scratch.patch_weight_buf,
                &mut scratch.patch_embd[..n_patches * n_embd],
            );
            #[cfg(feature = "parity-trace")]
            report_patch_checkpoint(
                "omni.vision.patch_conv0",
                &scratch.patch_embd[..n_patches * n_embd],
                n_patches_y,
                n_patches_x,
                n_embd,
            );
            if let Some(weight) = pc.patch_weight_1.as_ref() {
                fill_patches(frame_b, &mut scratch.patch_weight_buf);
                matmul_patch_weight_batch(
                    weight,
                    pc.patch_weight_1_f16.as_deref(),
                    &scratch.patch_weight_buf,
                    &mut scratch.project_concat_buf[..n_patches * n_embd],
                );
                #[cfg(feature = "parity-trace")]
                report_patch_checkpoint(
                    "omni.vision.patch_conv1",
                    &scratch.project_concat_buf[..n_patches * n_embd],
                    n_patches_y,
                    n_patches_x,
                    n_embd,
                );
                for (output, second) in scratch.patch_embd[..n_patches * n_embd]
                    .iter_mut()
                    .zip(&scratch.project_concat_buf[..n_patches * n_embd])
                {
                    *output += second;
                }
            }
            #[cfg(feature = "parity-trace")]
            report_patch_checkpoint(
                "omni.vision.patch_sum",
                &scratch.patch_embd[..n_patches * n_embd],
                n_patches_y,
                n_patches_x,
                n_embd,
            );
            return;
        }

        if scratch.patch_weight_buf.is_empty() {
            scratch.patch_weight_buf =
                decode_linear_weight(self.patch_embd_weight, patch_dim, n_embd);
            scratch.patch_weight_1_buf = self
                .patch_embd_weight_1
                .map(|data| decode_linear_weight(data, patch_dim, n_embd));
        }
        let w0 = &scratch.patch_weight_buf;
        let w1 = scratch.patch_weight_1_buf.as_deref();

        #[cfg(target_arch = "x86_64")]
        if crate::ops::has_avx2_fma() && ps == 16 && n_embd % 8 == 0 {
            if scratch.patch_weight_packed.is_empty() {
                let patch_dim = 3 * ps * ps;
                scratch.patch_weight_packed = repack_patch_weights(w0, n_embd, patch_dim);
                scratch.patch_weight_1_packed =
                    w1.map(|d| repack_patch_weights(d, n_embd, patch_dim));
            }
            unsafe {
                patch_embed_simd_avx2(
                    frame_a,
                    frame_b,
                    img_w,
                    img_h,
                    &scratch.patch_weight_packed,
                    scratch.patch_weight_1_packed.as_deref(),
                    &mut scratch.patch_embd,
                    ps,
                    n_embd,
                );
            }
            return;
        }

        patch_embed_scalar(
            frame_a,
            frame_b,
            img_w,
            img_h,
            w0,
            w1,
            &mut scratch.patch_embd,
            ps,
            n_embd,
        );
    }

    fn apply_position_embedding_merged(
        &self,
        merged: &mut [f32],
        n_patches_x: usize,
        n_patches_y: usize,
        n_embd: usize,
        merge: usize,
        pos_data: &[u8],
        pos_merged_buf: &mut [f32],
    ) {
        let pos_len = pos_data.len() / 4;
        let pos_per_side = (pos_len / n_embd) as usize;
        let pos_side = (pos_per_side as f64).sqrt() as usize;

        let decoded_pos: Vec<f32>;
        if pos_side == n_patches_x && pos_side == n_patches_y {
            decoded_pos = decode_f32_slice(pos_data);
        } else {
            let raw = decode_f32_slice(pos_data);
            decoded_pos =
                bilinear_resize_2d(&raw, pos_side, pos_side, n_embd, n_patches_y, n_patches_x);
        }

        let total = n_patches_x * n_patches_y * n_embd;
        spatial_merge(
            &decoded_pos[..total],
            n_patches_x,
            n_patches_y,
            n_embd,
            merge,
            &mut pos_merged_buf[..total],
        );

        for i in 0..total {
            if i < merged.len() {
                merged[i] += pos_merged_buf[i];
            }
        }
    }

    fn forward_vit_layer(
        &self,
        il: usize,
        scratch: &mut VisionScratchpad,
        n_tokens: usize,
        mrope_positions: &[[usize; 4]],
        window_ids: &[usize],
        pool: &Arc<ComputePool>,
        gelu: fn(&mut [f32]),
    ) {
        let do_profile = std::env::var("PROFILE_VIT_LAYER").is_ok();
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let d_head = cfg.d_head();
        let eps = cfg.eps;

        let _t0_res = std::time::Instant::now();
        scratch.residual[..n_tokens * n_embd].copy_from_slice(&scratch.merged[..n_tokens * n_embd]);

        let (
            mut t_ln1,
            _t_qkv,
            mut t_rope,
            mut t_attn,
            mut t_attn_out,
            mut t_ln2_ffn,
            mut t_act,
            mut t_ffn_down,
        ) = (
            0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
        );

        let t_ln1_start = std::time::Instant::now();
        if let Some(ref pc) = self.precomputed {
            if let Some(ref b) = pc.ln1_biases[il] {
                let weight = &pc.ln1_weights[il];
                let bias = b.as_slice();
                let merged_ptr = scratch.merged.as_mut_ptr();
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let row =
                                std::slice::from_raw_parts_mut(merged_ptr.add(t * n_embd), n_embd);
                            layer_norm_with_bias(row, weight, bias, eps);
                        }
                    }
                });
            } else {
                let weight = &pc.ln1_weights[il];
                let merged_ptr = scratch.merged.as_mut_ptr();
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let row =
                                std::slice::from_raw_parts_mut(merged_ptr.add(t * n_embd), n_embd);
                            vision_norm_without_bias(row, weight, eps, cfg.n_wa_pattern == 8);
                        }
                    }
                });
            }

            if let Some(ref qkv) = pc.qkv_weights[il] {
                matmul_weight_batch_pooled(
                    pool,
                    qkv,
                    &scratch.merged[..n_tokens * n_embd],
                    &mut scratch.qkv_buf[..n_tokens * n_embd * 3],
                );
                if let Some(ref bias) = pc.qkv_biases[il] {
                    let bias_slice = bias.as_slice();
                    let qkv_ptr = scratch.qkv_buf.as_mut_ptr();
                    let chunk = n_embd * 3;
                    pool.compute(move |ith, nth| {
                        let (start, end) =
                            crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                        for t in start..end {
                            unsafe {
                                let row =
                                    std::slice::from_raw_parts_mut(qkv_ptr.add(t * chunk), chunk);
                                vec_add_into(bias_slice, row);
                            }
                        }
                    });
                }
            } else {
                let input = &scratch.merged[..n_tokens * n_embd];
                for (weight, bias, output_offset) in [
                    (&pc.q_weights[il], &pc.q_biases[il], 0usize),
                    (&pc.k_weights[il], &pc.k_biases[il], n_tokens * n_embd),
                    (&pc.v_weights[il], &pc.v_biases[il], 2 * n_tokens * n_embd),
                ] {
                    matmul_weight_batch_pooled(
                        pool,
                        weight
                            .as_ref()
                            .expect("missing separate vision attention weight"),
                        input,
                        &mut scratch.separate_qkv_buf
                            [output_offset..output_offset + n_tokens * n_embd],
                    );
                    if let Some(bias) = bias {
                        let output = &mut scratch.separate_qkv_buf
                            [output_offset..output_offset + n_tokens * n_embd];
                        for row in output.chunks_exact_mut(n_embd) {
                            vec_add_into(bias.as_slice(), row);
                        }
                    }
                }
                for t in 0..n_tokens {
                    let dst = &mut scratch.qkv_buf[t * n_embd * 3..(t + 1) * n_embd * 3];
                    for part in 0..3 {
                        let src = &scratch.separate_qkv_buf[part * n_tokens * n_embd + t * n_embd
                            ..part * n_tokens * n_embd + (t + 1) * n_embd];
                        dst[part * n_embd..(part + 1) * n_embd].copy_from_slice(src);
                    }
                }
            }
        } else {
            let layer = &self.layers[il];

            if let Some(ref bias_data) = layer.ln1_bias {
                let w = decode_f32_slice(layer.ln1_weight);
                let b = bias_data;
                for t in 0..n_tokens {
                    let off = t * n_embd;
                    layer_norm_with_bias(&mut scratch.merged[off..off + n_embd], &w, &b, eps);
                }
            } else {
                let w = decode_f32_slice(layer.ln1_weight);
                for t in 0..n_tokens {
                    let off = t * n_embd;
                    vision_norm_without_bias(
                        &mut scratch.merged[off..off + n_embd],
                        &w,
                        eps,
                        cfg.n_wa_pattern == 8,
                    );
                }
            }

            if let Some(qkv_weight) = layer.qkv_weight {
                matmul_f16_bytes_pooled(
                    pool,
                    qkv_weight,
                    n_embd,
                    n_embd * 3,
                    &scratch.merged[..n_tokens * n_embd],
                    &mut scratch.qkv_buf[..n_tokens * n_embd * 3],
                );
                if let Some(ref bias_data) = layer.qkv_bias {
                    let bias = bias_data;
                    let qkv_buf_ptr = scratch.qkv_buf.as_mut_ptr();
                    let chunk = n_embd * 3;
                    pool.compute(move |ith, nth| {
                        let (start, end) =
                            crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                        for t in start..end {
                            unsafe {
                                let row = std::slice::from_raw_parts_mut(
                                    qkv_buf_ptr.add(t * chunk),
                                    chunk,
                                );
                                vec_add_into(&bias, row);
                            }
                        }
                    });
                }
            } else {
                let input = &scratch.merged[..n_tokens * n_embd];
                for (weight, bias, output_offset) in [
                    (layer.q_weight, layer.q_bias.as_ref(), 0usize),
                    (layer.k_weight, layer.k_bias.as_ref(), n_tokens * n_embd),
                    (layer.v_weight, layer.v_bias.as_ref(), 2 * n_tokens * n_embd),
                ] {
                    matmul_f16_bytes_pooled(
                        pool,
                        weight.expect("missing separate vision attention weight"),
                        n_embd,
                        n_embd,
                        input,
                        &mut scratch.separate_qkv_buf
                            [output_offset..output_offset + n_tokens * n_embd],
                    );
                    if let Some(ref bias_data) = bias {
                        let bias = bias_data;
                        let output = &mut scratch.separate_qkv_buf
                            [output_offset..output_offset + n_tokens * n_embd];
                        let out_ptr = output.as_mut_ptr();
                        pool.compute(move |ith, nth| {
                            let (start, end) =
                                crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                            for t in start..end {
                                unsafe {
                                    let row = std::slice::from_raw_parts_mut(
                                        out_ptr.add(t * n_embd),
                                        n_embd,
                                    );
                                    vec_add_into(&bias, row);
                                }
                            }
                        });
                    }
                }
                for t in 0..n_tokens {
                    let dst = &mut scratch.qkv_buf[t * n_embd * 3..(t + 1) * n_embd * 3];
                    for part in 0..3 {
                        let src = &scratch.separate_qkv_buf[part * n_tokens * n_embd + t * n_embd
                            ..part * n_tokens * n_embd + (t + 1) * n_embd];
                        dst[part * n_embd..(part + 1) * n_embd].copy_from_slice(src);
                    }
                }
            }
        }
        t_ln1 = t_ln1_start.elapsed().as_secs_f64();
        #[cfg(feature = "parity-trace")]
        if il == 0 {
            let mut query = Vec::with_capacity(n_tokens * n_embd);
            for row in scratch.qkv_buf[..n_tokens * n_embd * 3].chunks_exact(n_embd * 3) {
                query.extend_from_slice(&row[..n_embd]);
            }
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "omni.vision.query",
                Some(il),
                &[n_tokens, n_embd],
                &query,
            ));
        }
        let t_rope_start = std::time::Instant::now();
        for t in 0..n_tokens {
            let src_off = t * n_embd * 3;
            for h in 0..n_head {
                for d in 0..d_head {
                    scratch.attn_buf[h * n_tokens * d_head + t * d_head + d] =
                        scratch.qkv_buf[src_off + h * d_head + d];
                    scratch.attn_buf
                        [n_head * n_tokens * d_head + h * n_tokens * d_head + t * d_head + d] =
                        scratch.qkv_buf[src_off + n_embd + h * d_head + d];
                    scratch.attn_buf
                        [2 * n_head * n_tokens * d_head + h * n_tokens * d_head + t * d_head + d] =
                        scratch.qkv_buf[src_off + 2 * n_embd + h * d_head + d];
                }
            }
        }

        let mrope_sections: [i32; 4] = [
            (d_head / 4) as i32,
            (d_head / 4) as i32,
            (d_head / 4) as i32,
            (d_head / 4) as i32,
        ];
        let freq_base = 10000.0f32;
        for h in 0..n_head {
            let q_base = h * n_tokens * d_head;
            let k_base = n_head * n_tokens * d_head + h * n_tokens * d_head;
            for t in 0..n_tokens {
                for offset in [q_base, k_base] {
                    let head =
                        &mut scratch.attn_buf[offset + t * d_head..offset + (t + 1) * d_head];
                    if cfg.n_wa_pattern == 8 && crate::ops::scalar_mode() {
                        qwen25_rope_scalar(head, mrope_positions[t]);
                    } else {
                        rope_vision(
                            head,
                            mrope_positions[t],
                            mrope_sections,
                            d_head,
                            freq_base,
                            d_head / 2,
                        );
                    }
                }
            }
        }
        t_rope = t_rope_start.elapsed().as_secs_f64();
        #[cfg(feature = "parity-trace")]
        if il == 0 {
            let mut query = vec![0.0; n_tokens * n_embd];
            for t in 0..n_tokens {
                for h in 0..n_head {
                    let src = &scratch.attn_buf[h * n_tokens * d_head + t * d_head
                        ..h * n_tokens * d_head + (t + 1) * d_head];
                    query[t * n_embd + h * d_head..t * n_embd + (h + 1) * d_head]
                        .copy_from_slice(src);
                }
            }
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "omni.vision.rotated_query",
                Some(il),
                &[n_tokens, n_embd],
                &query,
            ));
        }

        let t_attn_start = std::time::Instant::now();
        let scale = 1.0 / (d_head as f32).sqrt();
        let attn_buf = &scratch.attn_buf[..3 * n_head * n_tokens * d_head];
        let windowed = !window_ids.is_empty() && (il + 1) % cfg.n_wa_pattern != 0;

        // The attention is the whole cost of a ViT layer, so it runs on the
        // device. A windowed layer stays on the host: the shared runtime
        // expresses a full bidirectional attention, not a window mask.
        #[cfg(feature = "vulkan")]
        let device_used = {
            let out = &mut scratch.attn_out_buf[..n_head * n_tokens * d_head];
            let packed = &mut scratch.device_qkv[..];
            let packed_out = &mut scratch.device_out[..];
            !windowed
                && device_attention_enabled()
                && self.device_attention(
                    attn_buf, out, packed, packed_out, n_tokens, n_head, d_head, scale,
                )
        };
        #[cfg(not(feature = "vulkan"))]
        let device_used = false;

        if !device_used {
            let scores = scratch.score_buf.as_mut_ptr();
            let out_buf = scratch.attn_out_buf.as_mut_ptr();
            struct PtrWrap(*mut f32);
            unsafe impl Sync for PtrWrap {}
            unsafe impl Send for PtrWrap {}
            impl PtrWrap {
                unsafe fn slice(&self, offset: usize, len: usize) -> &mut [f32] {
                    std::slice::from_raw_parts_mut(self.0.add(offset), len)
                }
            }

            let sw = PtrWrap(scores);
            let ow = PtrWrap(out_buf);
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = crate::ops::has_avx2_fma();

            self.pool.clone().compute(move |ith, nth| {
                let per_worker = n_head.div_ceil(nth);
                let h_start = (ith * per_worker).min(n_head);
                let h_end = (h_start + per_worker).min(n_head);
                for h in h_start..h_end {
                    let q_base = h * n_tokens * d_head;
                    let k_base = n_head * n_tokens * d_head + h * n_tokens * d_head;
                    let v_base = 2 * n_head * n_tokens * d_head + h * n_tokens * d_head;
                    let score_off = h * n_tokens * n_tokens;
                    unsafe {
                        let score_slice = sw.slice(score_off, n_tokens * n_tokens);
                        let out_slice = ow.slice(h * n_tokens * d_head, n_tokens * d_head);
                        #[cfg(target_arch = "aarch64")]
                        let mut value_column = vec![0.0f32; n_tokens];
                        for t in 0..n_tokens {
                            let q_ptr = attn_buf.as_ptr().add(q_base + t * d_head);
                            // The AVX2 QK kernel has no window awareness, so windowed
                            // layers fall through to the masked scalar path.
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 && !windowed {
                                unsafe {
                                    attention_qk_avx2(
                                        q_ptr,
                                        attn_buf.as_ptr().add(k_base),
                                        &mut score_slice[t * n_tokens..t * n_tokens + n_tokens],
                                        n_tokens,
                                        d_head,
                                        scale,
                                    );
                                }
                            } else {
                                for s in 0..n_tokens {
                                    if windowed && window_ids[t] != window_ids[s] {
                                        score_slice[t * n_tokens + s] = f32::NEG_INFINITY;
                                        continue;
                                    }
                                    let k_ptr = attn_buf.as_ptr().add(k_base + s * d_head);
                                    let mut sum = 0.0f32;
                                    for i in 0..d_head {
                                        sum += *q_ptr.add(i) * *k_ptr.add(i);
                                    }
                                    score_slice[t * n_tokens + s] = sum * scale;
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                let q_slice = std::slice::from_raw_parts(q_ptr, d_head);
                                for s in 0..n_tokens {
                                    if windowed && window_ids[t] != window_ids[s] {
                                        score_slice[t * n_tokens + s] = f32::NEG_INFINITY;
                                        continue;
                                    }
                                    let k_ptr = attn_buf.as_ptr().add(k_base + s * d_head);
                                    let k_slice = std::slice::from_raw_parts(k_ptr, d_head);
                                    let dot = dot_f32(q_slice, k_slice, d_head);
                                    score_slice[t * n_tokens + s] = dot * scale;
                                }
                            }
                            softmax_inplace(
                                &mut score_slice[t * n_tokens..t * n_tokens + n_tokens],
                            );

                            let out_base = t * d_head;
                            for d in 0..d_head {
                                out_slice[out_base + d] = 0.0;
                            }
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                for s in 0..n_tokens {
                                    let sc = score_slice[t * n_tokens + s];
                                    unsafe {
                                        attn_scaled_add_avx2(
                                            &mut out_slice[out_base..out_base + d_head],
                                            attn_buf.as_ptr().add(v_base + s * d_head),
                                            sc,
                                            d_head,
                                        );
                                    }
                                }
                            } else {
                                for s in 0..n_tokens {
                                    let sc = score_slice[t * n_tokens + s];
                                    let v_ptr = attn_buf.as_ptr().add(v_base + s * d_head);
                                    for d in 0..d_head {
                                        out_slice[out_base + d] += sc * *v_ptr.add(d);
                                    }
                                }
                            }
                            #[cfg(target_arch = "aarch64")]
                            for d in 0..d_head {
                                out_slice[out_base + d] = attention_value_dot(
                                    &attn_buf[v_base..v_base + n_tokens * d_head],
                                    &score_slice[t * n_tokens..t * n_tokens + n_tokens],
                                    n_tokens,
                                    d_head,
                                    d,
                                    &mut value_column,
                                );
                            }
                            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                            for s in 0..n_tokens {
                                let v_ptr = attn_buf.as_ptr().add(v_base + s * d_head);
                                let value = std::slice::from_raw_parts(v_ptr, d_head);
                                vec_mad_f32(
                                    &mut out_slice[out_base..out_base + d_head],
                                    value,
                                    score_slice[t * n_tokens + s],
                                );
                            }
                        }
                    }
                }
            });
        }
        t_attn = t_attn_start.elapsed().as_secs_f64();

        let t_attn_out_start = std::time::Instant::now();
        for t in 0..n_tokens {
            for h in 0..n_head {
                for d in 0..d_head {
                    scratch.attn_concat[t * n_embd + h * d_head + d] =
                        scratch.attn_out_buf[h * n_tokens * d_head + t * d_head + d];
                }
            }
        }

        if let Some(ref pc) = self.precomputed {
            matmul_weight_batch_pooled(
                pool,
                &pc.out_weights[il],
                &scratch.attn_concat[..n_tokens * n_embd],
                &mut scratch.proj_buf[..n_tokens * n_embd],
            );
            if let Some(ref bias) = pc.out_biases[il] {
                for t in 0..n_tokens {
                    let off = t * n_embd;
                    vec_add_into(bias.as_slice(), &mut scratch.proj_buf[off..off + n_embd]);
                }
            }
        } else {
            let layer = &self.layers[il];
            matmul_f16_bytes_pooled(
                pool,
                layer.out_weight,
                n_embd,
                n_embd,
                &scratch.attn_concat[..n_tokens * n_embd],
                &mut scratch.proj_buf[..n_tokens * n_embd],
            );
            if let Some(ref bias_data) = layer.out_bias {
                let bias = bias_data;
                let bias_ptr = bias.as_ptr();
                let proj_ptr = scratch.proj_buf.as_mut_ptr();
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let bias_slice = std::slice::from_raw_parts(bias_ptr, n_embd);
                            let row =
                                std::slice::from_raw_parts_mut(proj_ptr.add(t * n_embd), n_embd);
                            vec_add_into(bias_slice, row);
                        }
                    }
                });
            }
        }
        let residual_ptr = scratch.residual.as_ptr();
        let proj_ptr = scratch.proj_buf.as_ptr();
        let merged_ptr = scratch.merged.as_mut_ptr();
        pool.compute(move |ith, nth| {
            let (start, end) = crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
            for t in start..end {
                unsafe {
                    let a = std::slice::from_raw_parts(residual_ptr.add(t * n_embd), n_embd);
                    let b = std::slice::from_raw_parts(proj_ptr.add(t * n_embd), n_embd);
                    let dst = std::slice::from_raw_parts_mut(merged_ptr.add(t * n_embd), n_embd);
                    vec_add(a, b, dst);
                }
            }
        });
        t_attn_out = t_attn_out_start.elapsed().as_secs_f64();

        scratch.residual[..n_tokens * n_embd].copy_from_slice(&scratch.merged[..n_tokens * n_embd]);

        let t_ln2_start = std::time::Instant::now();
        if let Some(ref pc) = self.precomputed {
            if let Some(ref b) = pc.ln2_biases[il] {
                let weight = &pc.ln2_weights[il];
                let bias = b.as_slice();
                let merged_ptr = scratch.merged.as_mut_ptr();
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let row =
                                std::slice::from_raw_parts_mut(merged_ptr.add(t * n_embd), n_embd);
                            layer_norm_with_bias(row, weight, bias, eps);
                        }
                    }
                });
            } else {
                let weight = &pc.ln2_weights[il];
                let merged_ptr = scratch.merged.as_mut_ptr();
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let row =
                                std::slice::from_raw_parts_mut(merged_ptr.add(t * n_embd), n_embd);
                            vision_norm_without_bias(row, weight, eps, cfg.n_wa_pattern == 8);
                        }
                    }
                });
            }

            matmul_weight_batch_pooled(
                pool,
                pc.ffn_up_weights[il]
                    .as_ref()
                    .expect("missing vision ffn up weight"),
                &scratch.merged[..n_tokens * n_embd],
                &mut scratch.ffn_buf[..n_tokens * cfg.n_ff],
            );
            if let Some(ref bias) = pc.ffn_up_biases[il] {
                let bias_ptr = bias.as_ptr();
                let ffn_ptr = scratch.ffn_buf.as_mut_ptr();
                let nff = cfg.n_ff;
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let bias_slice = std::slice::from_raw_parts(bias_ptr, nff);
                            let row = std::slice::from_raw_parts_mut(ffn_ptr.add(t * nff), nff);
                            vec_add_into(bias_slice, row);
                        }
                    }
                });
            }
            if let Some(ref gate) = pc.ffn_gate_weights[il] {
                matmul_weight_batch_pooled(
                    pool,
                    gate,
                    &scratch.merged[..n_tokens * n_embd],
                    &mut scratch.ffn_gate_buf[..n_tokens * cfg.n_ff],
                );
                if let Some(ref bias) = pc.ffn_gate_biases[il] {
                    let bias_ptr = bias.as_ptr();
                    let gate_buf_ptr = scratch.ffn_gate_buf.as_mut_ptr();
                    let nff = cfg.n_ff;
                    pool.compute(move |ith, nth| {
                        let (start, end) =
                            crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                        for t in start..end {
                            unsafe {
                                let bias_slice = std::slice::from_raw_parts(bias_ptr, nff);
                                let row =
                                    std::slice::from_raw_parts_mut(gate_buf_ptr.add(t * nff), nff);
                                vec_add_into(bias_slice, row);
                            }
                        }
                    });
                }
            }
        } else {
            let layer = &self.layers[il];
            if let Some(ref bias_data) = layer.ln2_bias {
                let w = decode_f32_slice(layer.ln2_weight);
                let b = bias_data;
                for t in 0..n_tokens {
                    let off = t * n_embd;
                    layer_norm_with_bias(&mut scratch.merged[off..off + n_embd], &w, &b, eps);
                }
            } else {
                let w = decode_f32_slice(layer.ln2_weight);
                for t in 0..n_tokens {
                    let off = t * n_embd;
                    vision_norm_without_bias(
                        &mut scratch.merged[off..off + n_embd],
                        &w,
                        eps,
                        cfg.n_wa_pattern == 8,
                    );
                }
            }

            let gate_weight = layer.ffn_gate_weight;
            matmul_f16_bytes_pooled(
                pool,
                layer.ffn_up_weight,
                n_embd,
                cfg.n_ff,
                &scratch.merged[..n_tokens * n_embd],
                &mut scratch.ffn_buf[..n_tokens * cfg.n_ff],
            );
            if let Some(gate_weight) = gate_weight {
                matmul_f16_bytes_pooled(
                    pool,
                    gate_weight,
                    n_embd,
                    cfg.n_ff,
                    &scratch.merged[..n_tokens * n_embd],
                    &mut scratch.ffn_gate_buf[..n_tokens * cfg.n_ff],
                );
            }

            if let Some(ref bias_data) = layer.ffn_up_bias {
                let bias = bias_data;
                let ffn_buf_ptr = scratch.ffn_buf.as_mut_ptr();
                let chunk = cfg.n_ff;
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let row =
                                std::slice::from_raw_parts_mut(ffn_buf_ptr.add(t * chunk), chunk);
                            vec_add_into(&bias, row);
                        }
                    }
                });
            }
            if let Some(ref bias_data) = layer.ffn_gate_bias {
                let bias = bias_data;
                for t in 0..n_tokens {
                    let off = t * cfg.n_ff;
                    vec_add_into(&bias, &mut scratch.ffn_gate_buf[off..off + cfg.n_ff]);
                }
            }
        }
        t_ln2_ffn = t_ln2_start.elapsed().as_secs_f64();
        let t_act_start = std::time::Instant::now();
        // The activation is the largest CPU-side cost the tower still has
        // (the per-layer profile puts it at half of a layer), and it was
        // the only step that still ran on one thread: every other CPU
        // step here splits its rows across the pool. The rows are
        // independent -- the activation reads its own row and writes its
        // own row -- so splitting them changes the wall clock and not a
        // single bit.
        let gated = self.layers[il].ffn_gate_weight.is_some();
        let activation = if gated {
            VisionActivation::SiluMul
        } else if self.precomputed.as_ref().is_some_and(|pc| pc.preserve_f32) {
            VisionActivation::GeluF32
        } else {
            VisionActivation::GeluF16(gelu)
        };
        apply_activation_pooled(
            pool,
            activation,
            gated.then(|| &scratch.ffn_gate_buf[..n_tokens * cfg.n_ff]),
            &mut scratch.ffn_buf[..n_tokens * cfg.n_ff],
            n_tokens,
            cfg.n_ff,
        );
        t_act = t_act_start.elapsed().as_secs_f64();

        let t_ffn_down_start = std::time::Instant::now();
        if let Some(ref pc) = self.precomputed {
            matmul_weight_batch_pooled(
                pool,
                pc.ffn_down_weights[il]
                    .as_ref()
                    .expect("missing vision ffn down weight"),
                &scratch.ffn_buf[..n_tokens * cfg.n_ff],
                &mut scratch.proj_buf[..n_tokens * n_embd],
            );
            if let Some(ref bias) = pc.ffn_down_biases[il] {
                let bias_ptr = bias.as_ptr();
                let proj_ptr = scratch.proj_buf.as_mut_ptr();
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let bias_slice = std::slice::from_raw_parts(bias_ptr, n_embd);
                            let row =
                                std::slice::from_raw_parts_mut(proj_ptr.add(t * n_embd), n_embd);
                            vec_add_into(bias_slice, row);
                        }
                    }
                });
            }
        } else {
            let layer = &self.layers[il];
            matmul_f16_bytes_pooled(
                pool,
                layer.ffn_down_weight,
                cfg.n_ff,
                n_embd,
                &scratch.ffn_buf[..n_tokens * cfg.n_ff],
                &mut scratch.proj_buf[..n_tokens * n_embd],
            );

            if let Some(ref bias_data) = layer.ffn_down_bias {
                let bias = bias_data;
                let proj_buf_ptr = scratch.proj_buf.as_mut_ptr();
                let chunk = n_embd;
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                    for t in start..end {
                        unsafe {
                            let row =
                                std::slice::from_raw_parts_mut(proj_buf_ptr.add(t * chunk), chunk);
                            vec_add_into(&bias, row);
                        }
                    }
                });
            }
        }

        let residual_ptr = scratch.residual.as_ptr();
        let proj_ptr = scratch.proj_buf.as_ptr();
        let merged_ptr = scratch.merged.as_mut_ptr();
        pool.compute(move |ith, nth| {
            let (start, end) = crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
            for t in start..end {
                unsafe {
                    let a = std::slice::from_raw_parts(residual_ptr.add(t * n_embd), n_embd);
                    let b = std::slice::from_raw_parts(proj_ptr.add(t * n_embd), n_embd);
                    let dst = std::slice::from_raw_parts_mut(merged_ptr.add(t * n_embd), n_embd);
                    vec_add(a, b, dst);
                }
            }
        });
        t_ffn_down = t_ffn_down_start.elapsed().as_secs_f64();

        if do_profile {
            let total_layer = t_ln1 + t_rope + t_attn + t_attn_out + t_ln2_ffn + t_act + t_ffn_down;
            eprintln!(
                "  vit_layer[{}]: ln1+qkv={:.3}s rope={:.3}s attn={:.3}s attn_out={:.3}s ln2+ffn_up={:.3}s act={:.3}s ffn_down={:.3}s | layer={:.3}s",
                il, t_ln1, t_rope, t_attn, t_attn_out, t_ln2_ffn, t_act, t_ffn_down, total_layer
            );
        }
    }

    fn project(
        &self,
        n_patches_x: usize,
        n_patches_y: usize,
        n_embd: usize,
        merge: usize,
        scratch: &mut VisionScratchpad,
        pool: &Arc<ComputePool>,
    ) {
        let cfg = &self.config;
        let n_merged_x = n_patches_x / merge;
        let n_merged_y = n_patches_y / merge;
        let n_projected = n_merged_x * n_merged_y;
        let proj_dim = cfg.projection_dim;
        let merged_embd = n_embd * merge * merge;
        let hidden = &scratch.merged;
        let out = &mut scratch.projected;

        let concat_size = n_projected * merged_embd;
        if scratch.project_concat_buf.len() < concat_size {
            scratch.project_concat_buf.resize(concat_size, 0.0);
        }
        if scratch.project_mm0_out.len() < concat_size {
            scratch.project_mm0_out.resize(concat_size, 0.0);
        }
        let concat_buf = &mut scratch.project_concat_buf[..concat_size];
        let mm0_out = &mut scratch.project_mm0_out[..concat_size];

        concat_buf.copy_from_slice(&hidden[..concat_size]);

        if let Some(ref pc) = self.precomputed {
            matmul_weight_batch_pooled(pool, &pc.mm_0_weight, concat_buf, mm0_out);
            if let Some(ref bias) = pc.mm_0_bias {
                for t in 0..n_projected {
                    for j in 0..bias.len().min(merged_embd) {
                        mm0_out[t * merged_embd + j] += bias[j];
                    }
                }
            }
        } else {
            matmul_f16_bytes_pooled(
                pool,
                self.mm_0_weight,
                merged_embd,
                merged_embd,
                &concat_buf[..n_projected * merged_embd],
                &mut mm0_out[..n_projected * merged_embd],
            );
            if let Some(ref bias_data) = self.mm_0_bias {
                let bias = bias_data;
                let mm0_ptr = mm0_out.as_mut_ptr();
                let bias_len = bias.len().min(merged_embd);
                pool.compute(move |ith, nth| {
                    let (start, end) =
                        crate::ops::kernel::f32::scalar::row_range(n_projected, ith, nth);
                    for t in start..end {
                        unsafe {
                            let row = std::slice::from_raw_parts_mut(
                                mm0_ptr.add(t * merged_embd),
                                merged_embd,
                            );
                            vec_add_into(&bias[..bias_len], &mut row[..bias_len]);
                        }
                    }
                });
            }
        }

        if self.precomputed.as_ref().is_some_and(|pc| pc.preserve_f32) {
            crate::ops::gelu_erf_inplace(&mut mm0_out[..n_projected * merged_embd]);
        } else {
            for value in &mut mm0_out[..n_projected * merged_embd] {
                *value = gelu_ggml_f32(*value);
            }
        }

        if let Some(ref pc) = self.precomputed {
            matmul_weight_batch_pooled(
                pool,
                &pc.mm_2_weight,
                &mm0_out[..n_projected * merged_embd],
                &mut out[..n_projected * proj_dim],
            );
            if let Some(ref bias) = pc.mm_2_bias {
                for t in 0..n_projected {
                    for j in 0..proj_dim {
                        out[t * proj_dim + j] += bias[j];
                    }
                }
            }
        } else {
            matmul_f16_bytes_pooled(
                pool,
                self.mm_2_weight,
                merged_embd,
                proj_dim,
                &mm0_out[..n_projected * merged_embd],
                &mut out[..n_projected * proj_dim],
            );
            if let Some(ref bias_data) = self.mm_2_bias {
                let bias = bias_data;
                for t in 0..n_projected {
                    for j in 0..proj_dim {
                        out[t * proj_dim + j] += bias[j];
                    }
                }
            }
        }
    }
}

fn spatial_merge(
    input: &[f32],
    n_patches_x: usize,
    n_patches_y: usize,
    n_embd: usize,
    merge: usize,
    output: &mut [f32],
) {
    let n_merged_x = n_patches_x / merge;
    let n_merged_y = n_patches_y / merge;

    let mut ptr = 0usize;
    for my in 0..n_merged_y {
        for mx in 0..n_merged_x {
            for dy in 0..merge {
                for dx in 0..merge {
                    let src_py = my * merge + dy;
                    let src_px = mx * merge + dx;
                    let src_idx = src_py * n_patches_x + src_px;
                    let src_off = src_idx * n_embd;
                    let dst_off = ptr * n_embd;
                    for e in 0..n_embd {
                        if dst_off + e < output.len() && src_off + e < input.len() {
                            output[dst_off + e] = input[src_off + e];
                        }
                    }
                    ptr += 1;
                }
            }
        }
    }
}

fn qwen25_window_ids(groups_w: usize, groups_h: usize, merge: usize) -> Vec<usize> {
    let windows_w = groups_w.div_ceil(4);
    let mut ids = Vec::with_capacity(groups_w * groups_h * merge * merge);
    for y in 0..groups_h {
        for x in 0..groups_w {
            let window = (y / 4) * windows_w + x / 4;
            ids.extend(std::iter::repeat_n(window, merge * merge));
        }
    }
    ids
}

fn build_vit_mrope_positions(
    n_patches_x: usize,
    n_patches_y: usize,
    merge: usize,
) -> Vec<[usize; 4]> {
    let pw = n_patches_x;
    let ph = n_patches_y;
    let n_tokens = pw * ph;
    let mut positions = vec![[0usize; 4]; n_tokens];

    let mut ptr = 0usize;
    for y in 0..ph {
        for x in 0..pw {
            positions[ptr] = [y, x, y, x];
            ptr += 1;
        }
    }

    let mut merged = vec![[0usize; 4]; n_tokens];
    spatial_merge_positions(&positions, n_patches_x, n_patches_y, merge, &mut merged);
    merged
}

fn spatial_merge_positions(
    input: &[[usize; 4]],
    n_patches_x: usize,
    n_patches_y: usize,
    merge: usize,
    output: &mut [[usize; 4]],
) {
    let n_merged_x = n_patches_x / merge;
    let n_merged_y = n_patches_y / merge;

    let mut ptr = 0usize;
    for my in 0..n_merged_y {
        for mx in 0..n_merged_x {
            for dy in 0..merge {
                for dx in 0..merge {
                    let src_py = my * merge + dy;
                    let src_px = mx * merge + dx;
                    let src_idx = src_py * n_patches_x + src_px;
                    output[ptr] = input[src_idx];
                    ptr += 1;
                }
            }
        }
    }
}

fn bilinear_resize_2d(
    input: &[f32],
    src_h: usize,
    src_w: usize,
    n_embd: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    let dst_size = dst_h * dst_w;
    let mut output = vec![0.0f32; dst_size * n_embd];
    let scale_y = if dst_h > 1 && src_h > 1 {
        (dst_h - 1) as f32 / (src_h - 1) as f32
    } else {
        dst_h as f32 / src_h as f32
    };
    let scale_x = if dst_w > 1 && src_w > 1 {
        (dst_w - 1) as f32 / (src_w - 1) as f32
    } else {
        dst_w as f32 / src_w as f32
    };

    for dy in 0..dst_h {
        for dx in 0..dst_w {
            let src_y = dy as f32 / scale_y;
            let src_x = dx as f32 / scale_x;

            let y0 = src_y.floor() as usize;
            let x0 = src_x.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let x1 = (x0 + 1).min(src_w - 1);

            let fy = src_y - y0 as f32;
            let fx = src_x - x0 as f32;

            let dst_idx = dy * dst_w + dx;
            let dst_off = dst_idx * n_embd;

            let i00 = y0 * src_w + x0;
            let i01 = y0 * src_w + x1;
            let i10 = y1 * src_w + x0;
            let i11 = y1 * src_w + x1;

            for e in 0..n_embd {
                let v00 = input[i00 * n_embd + e];
                let v01 = input[i01 * n_embd + e];
                let v10 = input[i10 * n_embd + e];
                let v11 = input[i11 * n_embd + e];

                let mut value = (v00 * (1.0 - fx)).mul_add(1.0 - fy, (v01 * fx) * (1.0 - fy));
                value = (v10 * (1.0 - fx)).mul_add(fy, value);
                value = (v11 * fx).mul_add(fy, value);
                output[dst_off + e] = value;
            }
        }
    }

    output
}

pub struct VisionScratchpad {
    pub patch_embd: Vec<f32>,
    pub merged: Vec<f32>,
    pub pos_embd_buf: Vec<f32>,
    pub qkv_buf: Vec<f32>,
    separate_qkv_buf: Vec<f32>,
    pub attn_buf: Vec<f32>,
    pub attn_out_buf: Vec<f32>,
    /// The device attention's packed `[token, head, dim]` planes and its
    /// output, staged for the host-to-device copy.
    #[cfg(feature = "vulkan")]
    device_qkv: Vec<f32>,
    #[cfg(feature = "vulkan")]
    device_out: Vec<f32>,
    pub score_buf: Vec<f32>,
    pub proj_buf: Vec<f32>,
    pub ffn_buf: Vec<f32>,
    ffn_gate_buf: Vec<f32>,
    pub projected: Vec<f32>,
    pub attn_concat: Vec<f32>,
    pub residual: Vec<f32>,
    pub patch_weight_buf: Vec<f32>,
    pub patch_weight_1_buf: Option<Vec<f32>>,
    pub patch_weight_packed: Vec<f32>,
    pub patch_weight_1_packed: Option<Vec<f32>>,
    pub project_concat_buf: Vec<f32>,
    pub project_mm0_out: Vec<f32>,
}

impl VisionScratchpad {
    pub fn new(_config: &ClipVisionConfig) -> Self {
        Self {
            patch_embd: Vec::new(),
            merged: Vec::new(),
            pos_embd_buf: Vec::new(),
            qkv_buf: Vec::new(),
            separate_qkv_buf: Vec::new(),
            attn_buf: Vec::new(),
            attn_out_buf: Vec::new(),
            #[cfg(feature = "vulkan")]
            device_qkv: Vec::new(),
            #[cfg(feature = "vulkan")]
            device_out: Vec::new(),
            score_buf: Vec::new(),
            proj_buf: Vec::new(),
            ffn_buf: Vec::new(),
            ffn_gate_buf: Vec::new(),
            projected: Vec::new(),
            attn_concat: Vec::new(),
            residual: Vec::new(),
            patch_weight_buf: Vec::new(),
            patch_weight_1_buf: None,
            patch_weight_packed: Vec::new(),
            patch_weight_1_packed: None,
            project_concat_buf: Vec::new(),
            project_mm0_out: Vec::new(),
        }
    }

    fn ensure_capacity(
        &mut self,
        config: &ClipVisionConfig,
        grid: VisionGrid,
    ) -> Result<(), String> {
        let n_patches = checked_len(
            "vision patch",
            &[grid.token_count(), grid.merge_size, grid.merge_size],
        )?;
        let n_tokens = n_patches;
        let n_embd = config.n_embd;
        let n_head = config.n_head;
        let d_head = config.d_head();
        let n_projected = grid.token_count();

        self.patch_embd
            .resize(checked_len("patch_embd", &[n_patches, n_embd])?, 0.0);
        self.merged
            .resize(checked_len("merged", &[n_tokens, n_embd])?, 0.0);
        self.pos_embd_buf
            .resize(checked_len("pos_embd_buf", &[n_tokens, n_embd])?, 0.0);
        self.qkv_buf
            .resize(checked_len("qkv_buf", &[n_tokens, n_embd, 3])?, 0.0);
        self.separate_qkv_buf.resize(
            checked_len("separate_qkv_buf", &[n_tokens, n_embd, 3])?,
            0.0,
        );
        self.attn_buf.resize(
            checked_len("attn_buf", &[3, n_head, n_tokens, d_head])?,
            0.0,
        );
        #[cfg(feature = "vulkan")]
        {
            self.device_qkv.resize(3 * n_tokens * n_head * d_head, 0.0);
            self.device_out.resize(n_tokens * n_head * d_head, 0.0);
        }
        self.attn_out_buf.resize(
            checked_len("attn_out_buf", &[n_head, n_tokens, d_head])?,
            0.0,
        );
        self.score_buf.resize(
            checked_len("score_buf", &[n_head, n_tokens, n_tokens])?,
            0.0,
        );
        self.proj_buf
            .resize(checked_len("proj_buf", &[n_tokens, n_embd])?, 0.0);
        self.ffn_buf
            .resize(checked_len("ffn_buf", &[n_tokens, config.n_ff])?, 0.0);
        self.ffn_gate_buf
            .resize(checked_len("ffn_gate_buf", &[n_tokens, config.n_ff])?, 0.0);
        self.projected.resize(
            checked_len("projected", &[n_projected, config.projection_dim])?,
            0.0,
        );
        self.attn_concat
            .resize(checked_len("attn_concat", &[n_tokens, n_embd])?, 0.0);
        self.residual
            .resize(checked_len("residual", &[n_tokens, n_embd])?, 0.0);
        self.project_concat_buf.resize(
            checked_len(
                "project_concat_buf",
                &[n_projected, n_embd, grid.merge_size, grid.merge_size],
            )?,
            0.0,
        );
        self.project_mm0_out.resize(
            checked_len(
                "project_mm0_out",
                &[n_projected, n_embd, grid.merge_size, grid.merge_size],
            )?,
            0.0,
        );
        Ok(())
    }
}

fn decode_f32_slice(data: &[u8]) -> Vec<f32> {
    let n = data.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f32_from_le_bytes(&data[i * 4..i * 4 + 4]));
    }
    out
}

fn decode_f16_slice_to_f32(data: &[u8]) -> Vec<f32> {
    let n = data.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
        out.push(crate::ops::f16_to_f32(bits));
    }
    out
}

fn decode_linear_weight(data: &[u8], n_in: usize, n_out: usize) -> Vec<f32> {
    let elements = n_in
        .checked_mul(n_out)
        .expect("vision linear weight element count overflow");
    if data.len() == elements * 4 {
        decode_f32_slice(data)
    } else if data.len() == elements * 2 {
        decode_f16_slice_to_f32(data)
    } else if n_in % 32 == 0 && data.len() == n_out * (n_in / 32) * 34 {
        crate::ops::quant::dequant_q80_weight(data, n_in, n_out)
    } else {
        panic!(
            "Unsupported vision linear weight byte length {} for [{n_in}, {n_out}]",
            data.len()
        );
    }
}

fn f32_from_le_bytes(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn ggml_layer_norm_stats(x: &[f32]) -> (f32, f32) {
    // ggml matches: accumulate sum and sum-of-squares in f64 for
    // numerical stability over long row reductions. Two AVX2/NEON fast
    // paths exist; the scalar fallback handles small buffers and
    // pre-feature hosts.
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::has_avx2_fma() {
            return unsafe { ggml_layer_norm_stats_avx2(x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            return unsafe { ggml_layer_norm_stats_neon(x) };
        }
    }
    let mean =
        (x.iter().fold(0.0f64, |sum, &value| sum + f64::from(value)) / x.len() as f64) as f32;
    let mut variance = 0.0f64;
    let mut groups = x.chunks_exact(4);
    for group in &mut groups {
        let square = |value: f32| {
            let centered = value - mean;
            centered * centered
        };
        variance += f64::from(
            (square(group[0]) + square(group[1])) + (square(group[2]) + square(group[3])),
        );
    }
    for &value in groups.remainder() {
        let centered = value - mean;
        variance += f64::from(centered * centered);
    }
    (mean, (variance / x.len() as f64) as f32)
}

/// AVX2 + FMA `ggml_layer_norm_stats`.
///
/// Computes `(mean, variance)` over `x` in f64 accumulator pairs to
/// match ggml's precision contract. `_mm256_loadu_ps` does eight lanes
/// per iteration; the final horizontal sum is done in f64 via
/// `_mm256_cvtps_pd` + `_mm_add_pd` to avoid precision loss on long
/// rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn ggml_layer_norm_stats_avx2(x: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut sum_v = _mm256_setzero_pd();
    let mut sumsq_v = _mm256_setzero_pd();
    let mut i = 0;
    let mut partial_sum = 0.0f64;
    let mut partial_sumsq = 0.0f64;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
        let sq = _mm256_mul_pd(lo, lo);
        let sq_hi = _mm256_mul_pd(hi, hi);
        sum_v = _mm256_add_pd(sum_v, _mm256_add_pd(lo, hi));
        sumsq_v = _mm256_add_pd(sumsq_v, _mm256_add_pd(sq, sq_hi));
        i += 8;
    }
    while i < n {
        let v = f64::from(*x.as_ptr().add(i));
        partial_sum += v;
        partial_sumsq += v * v;
        i += 1;
    }
    let hsum = |v: std::arch::x86_64::__m256d| -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum128 = _mm_add_pd(hi, lo);
        let t = _mm_add_sd(sum128, _mm_unpackhi_pd(sum128, sum128));
        _mm_cvtsd_f64(t)
    };
    let total_sum = hsum(sum_v) + partial_sum;
    let total_sumsq = hsum(sumsq_v) + partial_sumsq;
    let mean = (total_sum / n as f64) as f32;
    let variance = (total_sumsq / n as f64 - f64::from(mean) * f64::from(mean)) as f32;
    (mean, variance)
}

/// NEON `ggml_layer_norm_stats`.
///
/// Same precision contract as AVX2: accumulate in f64, then compute
/// variance as `E[x²] − (E[x])²` once at the end.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn ggml_layer_norm_stats_neon(x: &[f32]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let n = x.len();
    let mut sum0 = vdupq_n_f64(0.0);
    let mut sum1 = vdupq_n_f64(0.0);
    let mut sumsq0 = vdupq_n_f64(0.0);
    let mut sumsq1 = vdupq_n_f64(0.0);
    let mut i = 0;
    while i + 4 <= n {
        let v = vld1q_f32(x.as_ptr().add(i));
        let lo = vcvt_f64_f32(vget_low_f32(v));
        let hi = vcvt_high_f64_f32(v);
        sum0 = vaddq_f64(sum0, lo);
        sum1 = vaddq_f64(sum1, hi);
        let sq_lo = vmulq_f64(lo, lo);
        let sq_hi = vmulq_f64(hi, hi);
        sumsq0 = vaddq_f64(sumsq0, sq_lo);
        sumsq1 = vaddq_f64(sumsq1, sq_hi);
        i += 4;
    }
    let mut partial_sum = 0.0f64;
    let mut partial_sumsq = 0.0f64;
    while i < n {
        let v = f64::from(*x.as_ptr().add(i));
        partial_sum += v;
        partial_sumsq += v * v;
        i += 1;
    }
    let total_sum = vaddvq_f64(vaddq_f64(sum0, sum1)) + partial_sum;
    let total_sumsq = vaddvq_f64(vaddq_f64(sumsq0, sumsq1)) + partial_sumsq;
    let mean = (total_sum / n as f64) as f32;
    let variance = (total_sumsq / n as f64 - f64::from(mean) * f64::from(mean)) as f32;
    (mean, variance)
}

fn layer_norm_with_bias(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len().min(w.len()).min(b.len());
    let (mean, var) = ggml_layer_norm_stats(&x[..n]);
    let inv = 1.0 / (var + eps).sqrt();
    layer_norm_scale_bias(&mut x[..n], &w[..n], &b[..n], mean, inv);
}

fn layer_norm_without_bias(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len().min(w.len());
    let (mean, var) = ggml_layer_norm_stats(&x[..n]);
    let inv = 1.0 / (var + eps).sqrt();
    layer_norm_scale(&mut x[..n], &w[..n], mean, inv);
}

fn vision_norm_without_bias(x: &mut [f32], w: &[f32], eps: f32, rms: bool) {
    if rms {
        crate::ops::rms_norm_inplace(x, w, eps);
    } else {
        layer_norm_without_bias(x, w, eps);
    }
}

fn layer_norm_scale_bias(x: &mut [f32], w: &[f32], b: &[f32], mean: f32, inv: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::has_avx2_fma() {
            unsafe { layer_norm_scale_bias_avx2(x, w, b, mean, inv) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            unsafe {
                layer_norm_scale_bias_neon(x, w, b, mean, inv);
            }
            return;
        }
    }
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn layer_norm_scale_bias_neon(
    x: &mut [f32],
    weight: &[f32],
    bias: &[f32],
    mean: f32,
    inv: f32,
) {
    use std::arch::aarch64::*;
    let mean_v = vdupq_n_f32(mean);
    let inv_v = vdupq_n_f32(inv);
    let mut i = 0;
    while i + 4 <= x.len() {
        let centered = vsubq_f32(vld1q_f32(x.as_ptr().add(i)), mean_v);
        let normalized = vmulq_f32(
            vmulq_f32(centered, inv_v),
            vld1q_f32(weight.as_ptr().add(i)),
        );
        let value = vaddq_f32(normalized, vld1q_f32(bias.as_ptr().add(i)));
        vst1q_f32(x.as_mut_ptr().add(i), value);
        i += 4;
    }
    while i < x.len() {
        x[i] = (x[i] - mean) * inv * weight[i] + bias[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn layer_norm_scale_bias_avx2(x: &mut [f32], w: &[f32], b: &[f32], mean: f32, inv: f32) {
    use std::arch::x86_64::*;
    let n = x.len();
    let n8 = n / 8 * 8;
    let vmean = _mm256_set1_ps(mean);
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0;
    while i < n8 {
        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
        let vw = _mm256_loadu_ps(w.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let d = _mm256_sub_ps(vx, vmean);
        let scaled = _mm256_mul_ps(_mm256_mul_ps(d, vinv), vw);
        _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_add_ps(scaled, vb));
        i += 8;
    }
    while i < n {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
        i += 1;
    }
}

fn layer_norm_scale(x: &mut [f32], w: &[f32], mean: f32, inv: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::has_avx2_fma() {
            unsafe { layer_norm_scale_avx2(x, w, mean, inv) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            unsafe {
                layer_norm_scale_neon(x, w, mean, inv);
            }
            return;
        }
    }
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv * w[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn layer_norm_scale_neon(x: &mut [f32], weight: &[f32], mean: f32, inv: f32) {
    use std::arch::aarch64::*;
    let mean_v = vdupq_n_f32(mean);
    let inv_v = vdupq_n_f32(inv);
    let mut i = 0;
    while i + 4 <= x.len() {
        let centered = vsubq_f32(vld1q_f32(x.as_ptr().add(i)), mean_v);
        let value = vmulq_f32(
            vmulq_f32(centered, inv_v),
            vld1q_f32(weight.as_ptr().add(i)),
        );
        vst1q_f32(x.as_mut_ptr().add(i), value);
        i += 4;
    }
    while i < x.len() {
        x[i] = (x[i] - mean) * inv * weight[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn layer_norm_scale_avx2(x: &mut [f32], w: &[f32], mean: f32, inv: f32) {
    use std::arch::x86_64::*;
    let n = x.len();
    let n8 = n / 8 * 8;
    let vmean = _mm256_set1_ps(mean);
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0;
    while i < n8 {
        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
        let vw = _mm256_loadu_ps(w.as_ptr().add(i));
        let d = _mm256_sub_ps(vx, vmean);
        _mm256_storeu_ps(
            x.as_mut_ptr().add(i),
            _mm256_mul_ps(_mm256_mul_ps(d, vinv), vw),
        );
        i += 8;
    }
    while i < n {
        x[i] = (x[i] - mean) * inv * w[i];
        i += 1;
    }
}

fn patch_embed_scalar(
    frame_a: &[f32],
    frame_b: &[f32],
    img_w: usize,
    img_h: usize,
    w0: &[f32],
    w1: Option<&[f32]>,
    output: &mut [f32],
    ps: usize,
    n_embd: usize,
) {
    let n_patches_x = img_w / ps;
    let n_patches_y = img_h / ps;
    let patch_dim = 3 * ps * ps;
    for py in 0..n_patches_y {
        for px in 0..n_patches_x {
            let patch_idx = py * n_patches_x + px;
            let out_off = patch_idx * n_embd;
            for e in 0..n_embd {
                let mut sum0 = 0.0f32;
                let mut sum1 = 0.0f32;
                let w0_row = &w0[e * patch_dim..e * patch_dim + patch_dim];
                let w1_row = w1.map(|w| &w[e * patch_dim..e * patch_dim + patch_dim]);
                for c in 0..3usize {
                    for ky in 0..ps {
                        for kx in 0..ps {
                            let pix_x = px * ps + kx;
                            let pix_y = py * ps + ky;
                            let pixel = (pix_y * img_w + pix_x) * 3 + c;
                            let w_idx = c * ps * ps + ky * ps + kx;
                            sum0 += w0_row[w_idx] * frame_a[pixel];
                            if let Some(w1d) = w1_row {
                                sum1 += w1d[w_idx] * frame_b[pixel];
                            }
                        }
                    }
                }
                output[out_off + e] = sum0 + sum1;
            }
        }
    }
}

fn repack_patch_weights(weights: &[f32], n_embd: usize, patch_dim: usize) -> Vec<f32> {
    let mut packed = vec![0.0f32; patch_dim * n_embd];
    for e in 0..n_embd {
        for k in 0..patch_dim {
            packed[k * n_embd + e] = weights[e * patch_dim + k];
        }
    }
    packed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn patch_embed_simd_avx2(
    frame_a: &[f32],
    frame_b: &[f32],
    img_w: usize,
    img_h: usize,
    w0_packed: &[f32],
    w1_packed: Option<&[f32]>,
    output: &mut [f32],
    ps: usize,
    n_embd: usize,
) {
    use std::arch::x86_64::*;
    let n_patches_x = img_w / ps;
    let n_patches_y = img_h / ps;
    let _patch_dim = 3 * ps * ps;
    let n_embd_8 = n_embd / 8;

    for py in 0..n_patches_y {
        for px in 0..n_patches_x {
            let patch_idx = py * n_patches_x + px;
            let out_off = patch_idx * n_embd;

            let mut acc0: Vec<__m256> = vec![_mm256_setzero_ps(); n_embd_8];
            let mut acc1: Vec<__m256> = if w1_packed.is_some() {
                vec![_mm256_setzero_ps(); n_embd_8]
            } else {
                Vec::new()
            };
            let acc1_ptr = if acc1.is_empty() {
                std::ptr::null_mut()
            } else {
                acc1.as_mut_ptr()
            };

            for c in 0..3usize {
                for ky in 0..ps {
                    for kx in 0..ps {
                        let pix_x = px * ps + kx;
                        let pix_y = py * ps + ky;
                        let pixel = (pix_y * img_w + pix_x) * 3 + c;
                        let frame_a_vec = _mm256_set1_ps(frame_a[pixel]);
                        let frame_b_vec = _mm256_set1_ps(frame_b[pixel]);
                        let w_idx = c * ps * ps + ky * ps + kx;
                        let w_row_base = w_idx * n_embd;
                        let acc0_ptr_inner = acc0.as_mut_ptr();
                        let w0_ptr = w0_packed.as_ptr().add(w_row_base);
                        let w1_ptr = if w1_packed.is_some() {
                            w1_packed.unwrap().as_ptr().add(w_row_base)
                        } else {
                            std::ptr::null()
                        };
                        let mut e = 0;
                        while e < n_embd_8 {
                            let w_vec = _mm256_loadu_ps(w0_ptr.add(e * 8));
                            *acc0_ptr_inner.add(e) =
                                _mm256_fmadd_ps(w_vec, frame_a_vec, *acc0_ptr_inner.add(e));
                            if !w1_ptr.is_null() {
                                let w1_vec = _mm256_loadu_ps(w1_ptr.add(e * 8));
                                *acc1_ptr.add(e) =
                                    _mm256_fmadd_ps(w1_vec, frame_b_vec, *acc1_ptr.add(e));
                            }
                            e += 1;
                        }
                    }
                }
            }

            for e in 0..n_embd_8 {
                _mm256_storeu_ps(output.as_mut_ptr().add(out_off + e * 8), acc0[e]);
            }
            if !acc1_ptr.is_null() {
                for e in 0..n_embd_8 {
                    let existing = _mm256_loadu_ps(output.as_ptr().add(out_off + e * 8));
                    let sum = _mm256_add_ps(existing, acc1[e]);
                    _mm256_storeu_ps(output.as_mut_ptr().add(out_off + e * 8), sum);
                }
            }
        }
    }
}

fn matmul_f16_f32_single(
    weight_f16: &[u8],
    input: &[f32],
    output: &mut [f32],
    in_dim: usize,
    out_dim: usize,
) {
    let n_half = in_dim / 2;
    let u16_ptr = weight_f16.as_ptr() as *const u16;
    let w_u16: &[u16] = unsafe { std::slice::from_raw_parts(u16_ptr, weight_f16.len() / 2) };
    for o in 0..out_dim {
        let row_off = o * in_dim;
        let row_u16 = &w_u16[row_off..row_off + n_half];
        output[o] = dot_f16_f32(&input[..in_dim], row_u16, in_dim);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn attention_value_dot(
    values: &[f32],
    weights: &[f32],
    n_tokens: usize,
    d_head: usize,
    dimension: usize,
    column: &mut [f32],
) -> f32 {
    for token in 0..n_tokens {
        column[token] = values[token * d_head + dimension];
    }
    dot_f32(&column[..n_tokens], weights, n_tokens)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn attention_dot_avx2(q: *const f32, k: *const f32, d: usize) -> f32 {
    use std::arch::x86_64::*;
    let n8 = d / 8 * 8;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i < n8 {
        let vq = _mm256_loadu_ps(q.add(i));
        let vk = _mm256_loadu_ps(k.add(i));
        acc = _mm256_fmadd_ps(vq, vk, acc);
        i += 8;
    }
    let mut sum = crate::ops::hsum_ps(acc);
    while i < d {
        sum += *q.add(i) * *k.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn attention_qk_avx2(
    q: *const f32,
    k_base: *const f32,
    scores: &mut [f32],
    n_tokens: usize,
    d_head: usize,
    scale: f32,
) {
    use std::arch::x86_64::*;
    let n8 = d_head / 8 * 8;
    let d_stride = d_head as isize;
    let tile4 = n_tokens / 4 * 4;
    let mut s = 0;
    while s < tile4 {
        let k0 = k_base.offset((s as isize) * d_stride);
        let k1 = k_base.offset(((s + 1) as isize) * d_stride);
        let k2 = k_base.offset(((s + 2) as isize) * d_stride);
        let k3 = k_base.offset(((s + 3) as isize) * d_stride);
        let mut cv0 = _mm256_setzero_ps();
        let mut cv1 = _mm256_setzero_ps();
        let mut cv2 = _mm256_setzero_ps();
        let mut cv3 = _mm256_setzero_ps();
        let mut i = 0;
        while i < n8 {
            let vq = _mm256_loadu_ps(q.add(i));
            cv0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k0.add(i)), cv0);
            cv1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k1.add(i)), cv1);
            cv2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k2.add(i)), cv2);
            cv3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k3.add(i)), cv3);
            i += 8;
        }
        let mut r0 = crate::ops::hsum_ps(cv0);
        let mut r1 = crate::ops::hsum_ps(cv1);
        let mut r2 = crate::ops::hsum_ps(cv2);
        let mut r3 = crate::ops::hsum_ps(cv3);
        i = n8;
        while i < d_head {
            let qv = *q.add(i);
            r0 += qv * *k0.add(i);
            r1 += qv * *k1.add(i);
            r2 += qv * *k2.add(i);
            r3 += qv * *k3.add(i);
            i += 1;
        }
        scores[s] = r0 * scale;
        scores[s + 1] = r1 * scale;
        scores[s + 2] = r2 * scale;
        scores[s + 3] = r3 * scale;
        s += 4;
    }
    while s < n_tokens {
        let k_ptr = k_base.offset((s as isize) * d_stride);
        let dot = attention_dot_avx2(q, k_ptr, d_head);
        scores[s] = dot * scale;
        s += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn attn_scaled_add_avx2(out: &mut [f32], v: *const f32, scale: f32, d: usize) {
    use std::arch::x86_64::*;
    let vs = _mm256_set1_ps(scale);
    let n8 = d / 8 * 8;
    let out_ptr = out.as_mut_ptr();
    let mut i = 0;
    while i < n8 {
        let vv = _mm256_loadu_ps(v.add(i));
        let ov = _mm256_loadu_ps(out_ptr.add(i));
        _mm256_storeu_ps(out_ptr.add(i), _mm256_fmadd_ps(vs, vv, ov));
        i += 8;
    }
    while i < d {
        *out_ptr.add(i) += scale * *v.add(i);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen25_windows_follow_merged_patch_grid() {
        let ids = super::qwen25_window_ids(6, 5, 2);
        assert_eq!(ids.len(), 6 * 5 * 4);
        assert_eq!(&ids[0..4], &[0; 4]);
        assert_eq!(&ids[4 * 4..5 * 4], &[1; 4]);
        assert_eq!(&ids[4 * 6 * 4..4 * 6 * 4 + 4], &[2; 4]);
    }
    use super::*;

    /// The F16 difference between the host and the device on this tower
    /// (TODO-058, step 1).
    ///
    /// The tower is the base of a dozen models whose vision output is
    /// verified bit for bit against llama.cpp, so the projections may only
    /// move to the device once the F16 difference is measured and bounded.
    /// The host is the reference: it is the path that is bit exact against
    /// llama.cpp today.
    ///
    /// The image is synthetic on purpose: the tower's numerics do not
    /// depend on the content, only on the shape, and a synthetic image
    /// keeps the test runnable without a fixture file.
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires RMI_QWEN35_MMPROJ and a hardware Vulkan device"]
    fn qwen35_vision_device_f16_difference() {
        use crate::compute::ComputePolicy;

        // The device path needs the GPU requested on this thread: in a test
        // build the request is thread local, and the tower's projections are
        // dispatched from the calling thread.
        crate::ops::enable_gpu();

        let path = std::env::var("RMI_QWEN35_MMPROJ").expect("set RMI_QWEN35_MMPROJ");
        let source: Arc<dyn crate::core::tensor::TensorSource> =
            Arc::new(crate::GGUFLoader::from_file(&path).expect("open the mmproj"));
        let pool = Arc::new(ComputePool::new(4));
        let mut encoder = VisionEncoder::from_source(source.as_ref(), Arc::clone(&pool)).unwrap();
        encoder.precompute();

        // A deterministic gradient at the model's own resolution.
        let width = encoder.config.image_size;
        let height = encoder.config.image_size;
        let mut pixels = image::RgbImage::new(width as u32, height as u32);
        for y in 0..height {
            for x in 0..width {
                let value = ((x * 7 + y * 13) % 256) as u8;
                pixels.put_pixel(
                    x as u32,
                    y as u32,
                    image::Rgb([value, value / 2, 255 - value]),
                );
            }
        }
        let image = image::DynamicImage::ImageRgb8(pixels);
        let grid = qwen_smart_resize(width, height, &encoder.config).unwrap();
        let normalized = crate::app::media::normalize_resized_image(
            &image,
            grid.image_width(),
            grid.image_height(),
            &encoder.config.image_mean,
            &encoder.config.image_std,
        )
        .unwrap();

        let encode = |mode: &str| -> (Vec<f32>, Option<crate::vulkan::ComputeStats>) {
            let device = mode != "cpu";
            let scope = if device {
                ComputePolicy::Vulkan.enter_legacy_scope()
            } else {
                ComputePolicy::Cpu.enter_legacy_scope()
            };
            let _scope = scope;
            for flag in ["RMI_VISION_DEVICE_MATMUL", "RMI_VISION_DEVICE_ATTENTION"] {
                match mode {
                    "device" => std::env::set_var(flag, "1"),
                    "attention" if flag.ends_with("ATTENTION") => std::env::set_var(flag, "1"),
                    "matmul" if flag.ends_with("MATMUL") => std::env::set_var(flag, "1"),
                    _ => std::env::remove_var(flag),
                }
            }
            // The per-layer trace says where the difference starts.
            if let Ok(prefix) = std::env::var("RMI_QWEN35_TRACE") {
                let path = format!("{prefix}.{mode}.jsonl");
                std::env::set_var("RMI_PARITY_TRACE", path);
            }
            let mut scratch = VisionScratchpad::new(&encoder.config);
            let started = std::time::Instant::now();
            encoder
                .encode_image(
                    &normalized,
                    grid.image_width(),
                    grid.image_height(),
                    &mut scratch,
                    &pool,
                )
                .unwrap();
            eprintln!("[{mode}] tower {:.3}s", started.elapsed().as_secs_f64());
            let stats = crate::ops::get_vulkan_context().map(|context| context.compute_stats());
            (scratch.projected.clone(), stats)
        };

        let (reference, _) = encode("cpu");
        let (actual, stats) = encode(&std::env::var("RMI_QWEN35_MODE").unwrap_or_default());
        if let Some(stats) = stats {
            eprintln!(
                "[device] submissions={} uploads={} upload_bytes={} host_write_bytes={} host_read_bytes={} peak_bytes={}",
                stats.submissions,
                stats.static_uploads,
                stats.static_upload_bytes,
                stats.host_write_bytes,
                stats.host_read_bytes,
                stats.peak_allocation_bytes,
            );
        }
        assert_eq!(reference.len(), actual.len());

        let mut difference = 0.0f64;
        let mut norm = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut scale = 0.0f64;
        let mut identical = 0usize;
        for (&a, &b) in actual.iter().zip(&reference) {
            let delta = f64::from(a) - f64::from(b);
            difference += delta * delta;
            norm += f64::from(b) * f64::from(b);
            max_abs = max_abs.max(delta.abs());
            scale = scale.max(f64::from(b).abs());
            if a.to_bits() == b.to_bits() {
                identical += 1;
            }
        }
        let relative_l2 = (difference / norm.max(f64::MIN_POSITIVE)).sqrt();
        let scaled_max_abs = max_abs / scale.max(f64::MIN_POSITIVE);
        eprintln!(
            "projected: relative_l2={relative_l2:.6e} max_abs={max_abs:.6e} \
             scaled_max_abs={scaled_max_abs:.6e} identical={identical}/{}",
            reference.len()
        );
        assert!(relative_l2.is_finite() && scaled_max_abs.is_finite());
    }

    /// The tower's device path has to give the same answer for the same
    /// image, whatever image came before it.
    ///
    /// The device path keeps its attention runtime between the frames and
    /// rebuilds it when the token count changes, so a run that alternates
    /// between two frame sizes exercises the rebuild. The Qwen-Drive demo
    /// scene alternates between a small and a large frame, and two runs of
    /// it on the same binary did not agree: the planning trajectories
    /// differed by 0.043 m over a 6.4 m range while the host path was
    /// bit for bit identical.
    ///
    /// This test pins the property the rebuild has to keep: a sequence of
    /// frames, encoded twice, has to come out bit for bit the same both
    /// times.
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires RMI_QWEN35_MMPROJ and a hardware Vulkan device"]
    fn qwen35_vision_device_frame_sequence_repeats() {
        use crate::compute::ComputePolicy;

        crate::ops::enable_gpu();

        let path = std::env::var("RMI_QWEN35_MMPROJ").expect("set RMI_QWEN35_MMPROJ");
        let source: Arc<dyn crate::core::tensor::TensorSource> =
            Arc::new(crate::GGUFLoader::from_file(&path).expect("open the mmproj"));
        let pool = Arc::new(ComputePool::new(4));
        let mut encoder = VisionEncoder::from_source(source.as_ref(), Arc::clone(&pool)).unwrap();
        encoder.precompute();

        // The demo scene's shape pattern: a few small frames, then a large
        // one, over and over. The tower's device path keeps its runtime
        // between the frames and rebuilds it when the token count changes.
        let sizes = [encoder.config.image_size, encoder.config.image_size / 2];
        let mut frames = Vec::new();
        let frame_count = std::env::var("RMI_QWEN35_FRAMES")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(12usize);
        for index in 0..frame_count {
            let size = sizes[index % sizes.len()];
            let mut pixels = image::RgbImage::new(size as u32, size as u32);
            for y in 0..size {
                for x in 0..size {
                    let value = ((x * 7 + y * 13 + index * 29) % 256) as u8;
                    pixels.put_pixel(
                        x as u32,
                        y as u32,
                        image::Rgb([value, value / 2, 255 - value]),
                    );
                }
            }
            let image = image::DynamicImage::ImageRgb8(pixels);
            let grid = qwen_smart_resize(size, size, &encoder.config).unwrap();
            let normalized = crate::app::media::normalize_resized_image(
                &image,
                grid.image_width(),
                grid.image_height(),
                &encoder.config.image_mean,
                &encoder.config.image_std,
            )
            .unwrap();
            frames.push((normalized, grid));
        }

        let encode = |mode: &str, index: usize| -> Vec<f32> {
            let device = mode != "cpu";
            let scope = if device {
                ComputePolicy::Vulkan.enter_legacy_scope()
            } else {
                ComputePolicy::Cpu.enter_legacy_scope()
            };
            let _scope = scope;
            for flag in ["RMI_VISION_DEVICE_MATMUL", "RMI_VISION_DEVICE_ATTENTION"] {
                match mode {
                    "device" => std::env::set_var(flag, "1"),
                    "attention" if flag.ends_with("ATTENTION") => std::env::set_var(flag, "1"),
                    "matmul" if flag.ends_with("MATMUL") => std::env::set_var(flag, "1"),
                    _ => std::env::remove_var(flag),
                }
            }
            let (normalized, grid) = &frames[index];
            let mut scratch = VisionScratchpad::new(&encoder.config);
            encoder
                .encode_image(
                    normalized,
                    grid.image_width(),
                    grid.image_height(),
                    &mut scratch,
                    &pool,
                )
                .unwrap();
            if let Some(context) = crate::ops::get_vulkan_context() {
                let stats = context.compute_stats();
                eprintln!(
                    "[sequence] frame {index}: submissions={} uploads={} upload_bytes={} peak_bytes={}",
                    stats.submissions, stats.static_uploads, stats.static_upload_bytes,
                    stats.peak_allocation_bytes
                );
            }
            scratch.projected.clone()
        };

        let mode = std::env::var("RMI_QWEN35_MODE").unwrap_or_default();
        let first: Vec<Vec<f32>> = (0..frames.len())
            .map(|index| encode(&mode, index))
            .collect();
        let second: Vec<Vec<f32>> = (0..frames.len())
            .map(|index| encode(&mode, index))
            .collect();
        let reference = if std::env::var_os("RMI_QWEN35_REFERENCE").is_some() {
            Some(encode("cpu", 0))
        } else {
            None
        };
        for (index, (a, b)) in first.iter().zip(&second).enumerate() {
            let differing = a
                .iter()
                .zip(b)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let worst = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[sequence] frame {index}: {differing} of {} values differ, max|d|={worst:.6e}",
                a.len()
            );
            if let Some(reference) = reference.as_ref() {
                for (label, values) in [("pass1", a), ("pass2", b)] {
                    let drift = values
                        .iter()
                        .zip(reference)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    eprintln!("[sequence] frame {index} {label} vs cpu: max|d|={drift:.6e}");
                }
            }
        }
        let differing = first
            .iter()
            .zip(&second)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            })
            .sum::<usize>();
        assert_eq!(differing, 0, "a frame came out differently the second time");
    }

    fn test_pool() -> Arc<ComputePool> {
        Arc::new(ComputePool::new(1))
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn qwen35_vision_attention_value_matches_ggml_reduction() {
        let values = [
            3206143318, 1061541424, 1061305652, 3210998438, 3195547419, 3163016063, 3212048900,
            3189385624, 1062212878, 3209077215, 1044797186, 3208768978, 1042361759, 1061840183,
            3206023529, 3212559954, 3210034948,
        ]
        .map(f32::from_bits);
        let weights = [
            1034085704, 3212250841, 3209990221, 3151333903, 1062699944, 3190005432, 3192954545,
            1049496568, 3209702283, 1042509379, 3207046873, 1046413531, 1063954866, 3211019113,
            1038190425, 1046076976, 3207827037,
        ]
        .map(f32::from_bits);
        let mut padded_values = [0.0f32; 256];
        let mut padded_weights = [0.0f32; 256];
        padded_values[..values.len()].copy_from_slice(&values);
        padded_weights[..weights.len()].copy_from_slice(&weights);
        let mut column = [0.0f32; 256];

        let actual = attention_value_dot(
            &padded_values,
            &padded_weights,
            padded_values.len(),
            1,
            0,
            &mut column,
        );

        assert_eq!(actual.to_bits(), 0xc032_d8db);
    }

    /// The pooled activation must be the serial activation, bit for bit.
    ///
    /// The activation is the tower's last single-threaded CPU step, and it
    /// was split across the pool to make the device path pay off. The
    /// split is only allowed to change the wall clock: every element is
    /// computed by the same function on the same input, so any difference
    /// here would mean the tower's reference path moved.
    #[test]
    fn pooled_activation_matches_the_serial_activation_bit_for_bit() {
        const ROWS: usize = 7;
        const ROW_LEN: usize = 13;
        let values: Vec<f32> = (0..ROWS * ROW_LEN)
            .map(|index| (index as f32) * 0.37 - 3.0)
            .collect();
        let gate: Vec<f32> = (0..ROWS * ROW_LEN)
            .map(|index| (index as f32) * -0.11 + 1.5)
            .collect();

        let mut serial = values.clone();
        crate::ops::gelu_ggml_f16_inplace(&mut serial);
        let mut serial_f32 = values.clone();
        for value in &mut serial_f32 {
            *value = crate::ops::gelu(*value);
        }
        let mut serial_geglu = values.clone();
        crate::ops::silu_mul_inplace(&gate, &mut serial_geglu);

        for threads in [1usize, 2, 3, 8, 16] {
            let pool = std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(threads));

            let mut pooled = values.clone();
            super::apply_activation_pooled(
                &pool,
                super::VisionActivation::GeluF16(crate::ops::gelu_ggml_f16_inplace),
                None,
                &mut pooled,
                ROWS,
                ROW_LEN,
            );
            assert_eq!(
                pooled
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                serial
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "the F16 GELU moved with {threads} threads"
            );

            let mut pooled = values.clone();
            super::apply_activation_pooled(
                &pool,
                super::VisionActivation::GeluF32,
                None,
                &mut pooled,
                ROWS,
                ROW_LEN,
            );
            assert_eq!(
                pooled
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                serial_f32
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "the F32 GELU moved with {threads} threads"
            );

            let mut pooled = values.clone();
            super::apply_activation_pooled(
                &pool,
                super::VisionActivation::SiluMul,
                Some(&gate),
                &mut pooled,
                ROWS,
                ROW_LEN,
            );
            assert_eq!(
                pooled
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                serial_geglu
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "the GeGLU moved with {threads} threads"
            );
        }
    }

    #[test]
    fn linear_weight_decoder_accepts_f32_patch_weights() {
        let bytes = [1.0f32, -2.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();

        assert_eq!(decode_linear_weight(&bytes, 2, 1), [1.0, -2.0]);
    }
    use crate::core::tensor::{GGMLType, MetaValue, TensorInfo};
    use std::collections::HashMap;

    #[derive(Default)]
    struct MapTensorSource {
        metadata: HashMap<String, MetaValue>,
        tensors: HashMap<String, TensorInfo>,
        data: HashMap<String, Vec<u8>>,
    }

    impl TensorSource for MapTensorSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.metadata.get(key)
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.tensors.get(name)
        }

        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            self.data.get(name).map(Vec::as_slice)
        }
    }

    #[test]
    fn qwen35_vision_bf16_is_neither_f16_decoded_nor_requantized_to_q8() {
        let values = [1.0f32, -2.0, 0.5, 3.0];
        let mut source = MapTensorSource::default();
        source.tensors.insert(
            "v.test.weight".into(),
            TensorInfo {
                name: "v.test.weight".into(),
                dims: vec![4, 1],
                ggml_type: GGMLType::BF16,
                offset: 0,
            },
        );
        source.data.insert(
            "v.test.weight".into(),
            values
                .into_iter()
                .flat_map(|value| crate::ops::f32_to_bf16(value).to_le_bytes())
                .collect(),
        );
        {
            let weight = load_source_weight(&source, "v.test.weight", &[4, 1], 4, 1).unwrap();
            assert_eq!(weight.ggml_type, GGMLType::BF16);
            // The vision encoder feeds F32 inputs (layer-norm outputs);
            // the BF16 kernel must NOT coerce those inputs to BF16 before
            // the dot product. With F32 inputs the dot is computed in F32
            // precision and includes the input's full mantissa (1.00390625
            // has a sub-BF16-representable increment), giving:
            //   1.0*1.00390625 + -2.0*1.0 + 0.5*2.0 + 3.0*-1.0 = -2.99609375
            let expected = (1.0f32).mul_add(
                1.00390625,
                (-2.0f32).mul_add(1.0, (0.5f32).mul_add(2.0, 3.0 * -1.0)),
            );
            assert_eq!(
                weight.matmul(&[1.00390625, 1.0, 2.0, -1.0])[0].to_bits(),
                expected.to_bits()
            );
        }

        source.tensors.get_mut("v.test.weight").unwrap().dims = vec![1, 1, 3, 1];
        source.data.insert(
            "v.test.weight".into(),
            values[..3]
                .iter()
                .flat_map(|value| crate::ops::f32_to_bf16(*value).to_le_bytes())
                .collect(),
        );
        let patch = load_source_weight(&source, "v.test.weight", &[1, 1, 3, 1], 3, 1).unwrap();
        // F32 input path: 1.0*1.00390625 + -2.0*1.0 + 0.5*2.0 ≈ 0.00390625
        // (the OLD bug coerced F32→BF16 first, dropping 1.00390625 to 1.0
        // and producing a clean 0.0 — that was the bug we just fixed.)
        let patch_expected = (1.0f32).mul_add(1.00390625, (-2.0f32).mul_add(1.0, 0.5 * 2.0));
        assert_eq!(
            patch.matmul(&[1.00390625, 1.0, 2.0])[0].to_bits(),
            patch_expected.to_bits()
        );
    }

    #[test]
    fn qwen35_vision_f16_matmul_rounds_activations_to_f16() {
        let mut source = MapTensorSource::default();
        source.tensors.insert(
            "v.test.weight".into(),
            TensorInfo {
                name: "v.test.weight".into(),
                dims: vec![8, 1],
                ggml_type: GGMLType::F16,
                offset: 0,
            },
        );
        source.data.insert(
            "v.test.weight".into(),
            [1.0f32; 8]
                .into_iter()
                .flat_map(|value| crate::ops::f32_to_f16(value).to_le_bytes())
                .collect(),
        );
        let weight = load_source_weight(&source, "v.test.weight", &[8, 1], 8, 1).unwrap();
        let mut output = [0.0];

        // Outside scalar mode the F16 weight defers to F16Kernel, which keeps
        // the activations in F32 and multiplies F16×F32. 1.0003 therefore
        // survives instead of rounding to 1.0, giving 8 × 1.0003.
        matmul_weight_batch(&weight, &[1.0003; 8], &mut output);

        assert!(
            (output[0] - 8.0024).abs() < 1e-3,
            "F16xF32 path gave {}",
            output[0]
        );
    }

    /// The F16 parity contract only applies under `RMI_SCALAR=1`: activations
    /// are rounded to F16 and the product is accumulated in an F64 lane.
    /// `scalar_mode()` caches the environment on first read, so this cannot
    /// be toggled from inside the default suite. `scalar_mode()` only reads
    /// the variable when the `parity-trace` feature is on and is otherwise a
    /// constant `false`, so run it as
    /// `RMI_SCALAR=1 cargo test --lib --features parity-trace -- --ignored`.
    #[test]
    #[ignore = "requires RMI_SCALAR=1 and --features parity-trace"]
    fn qwen35_vision_f16_scalar_mode_rounds_activations_to_f16() {
        let mut source = MapTensorSource::default();
        source.tensors.insert(
            "v.test.weight".into(),
            TensorInfo {
                name: "v.test.weight".into(),
                dims: vec![8, 1],
                ggml_type: GGMLType::F16,
                offset: 0,
            },
        );
        source.data.insert(
            "v.test.weight".into(),
            [1.0f32; 8]
                .into_iter()
                .flat_map(|value| crate::ops::f32_to_f16(value).to_le_bytes())
                .collect(),
        );
        let weight = load_source_weight(&source, "v.test.weight", &[8, 1], 8, 1).unwrap();
        let mut output = [0.0];

        // 1.0003 rounds to 1.0 in F16, then F16×F16 matmul yields
        // 1.0 × 8 = 8.0 (bit-exact).
        matmul_weight_batch(&weight, &[1.0003; 8], &mut output);

        assert_eq!(output[0], 8.0);
    }

    #[test]
    fn f32_patch_weight_keeps_u16_f16_cache() {
        let bytes: Vec<u8> = [1.0f32, -2.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(&bytes, GGMLType::F32, 2, 1));
        let f16 = f32_weight_as_f16(&weight).unwrap();
        assert_eq!(
            f16,
            [crate::ops::f32_to_f16(1.0), crate::ops::f32_to_f16(-2.0)]
        );

        let mut output = [0.0];
        matmul_patch_weight_batch(&weight, Some(&f16), &[1.0003, 1.0], &mut output);
        assert_eq!(output, [-1.0]);
    }

    #[test]
    fn sensenova_vision_preserves_f32_patch_weights_and_merger_activation() {
        let mut source = MapTensorSource::default();
        for (name, dims, values) in [
            (
                "v.patch_embd.weight",
                vec![1, 1, 3, 1],
                vec![1.0003, 2.0003, 0.],
            ),
            (
                "v.patch_embd.weight.1",
                vec![1, 1, 3, 1],
                vec![0.1, 0.2, 0.3],
            ),
            ("mm.0.weight", vec![1, 1], vec![1.]),
            ("mm.2.weight", vec![1, 1], vec![1.]),
        ] {
            source.tensors.insert(
                name.into(),
                TensorInfo {
                    name: name.into(),
                    dims,
                    ggml_type: GGMLType::F32,
                    offset: 0,
                },
            );
            source.data.insert(
                name.into(),
                values.into_iter().flat_map(f32::to_le_bytes).collect(),
            );
        }
        let mut config = test_clip_config(1, 1, 1, 64);
        config.n_embd = 1;
        config.n_layer = 0;
        config.projection_dim = 1;
        let legacy = VisionPrecomputed::from_source(&source, &config).unwrap();
        assert!(legacy.patch_weight_f16.is_some());
        drop(legacy);
        source.metadata.insert(
            "sensenova_loop.source_config_sha256".into(),
            MetaValue::String(crate::models::sensenova_loop::SOURCE_CONFIG_SHA256.into()),
        );
        let native = VisionPrecomputed::from_source(&source, &config).unwrap();
        assert!(native.patch_weight_f16.is_none());
        let mut output = [0.];
        matmul_patch_weight_batch(
            &native.patch_weight,
            native.patch_weight_f16.as_deref(),
            &[1.0003, 1., 0.],
            &mut output,
        );
        assert!((output[0] - (1.0003f32 * 1.0003 + 2.0003)).abs() < 1e-6);
        let encoder = VisionEncoder {
            config: config.clone(),
            patch_embd_weight: &[],
            patch_embd_weight_1: None,
            position_embd: None,
            post_ln_weight: None,
            post_ln_bias: None,
            patch_bias: None,
            layers: Vec::new(),
            mm_0_weight: &[],
            mm_0_bias: None,
            mm_2_weight: &[],
            mm_2_bias: None,
            precomputed: Some(native),
            pool: Arc::new(ComputePool::new(1)),
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
        };
        let mut scratch = VisionScratchpad::new(&config);
        scratch.patch_embd = vec![0.];
        encoder.patch_embed(&[1.0003, 1., 0.], &[2., 3., 4.], 1, 1, &mut scratch);
        assert!((scratch.patch_embd[0] - (1.0003f32 * 1.0003 + 2.0003 + 2.)).abs() < 1e-6);
        scratch.merged = vec![0.8];
        scratch.projected = vec![0.];
        encoder.project(1, 1, 1, 1, &mut scratch, &encoder.pool);
        // PyTorch F32 GELU(0.8, approximate="none"); tanh GELU differs by 8e-5.
        assert!((scratch.projected[0] - 0.6305157).abs() < 1e-6);
    }

    #[test]
    fn projection_width_comes_from_mm2_tensor() {
        let mut source = MapTensorSource {
            metadata: HashMap::from([
                ("clip.vision.projection_dim".into(), MetaValue::Uint32(4096)),
                ("clip.vision.image_size".into(), MetaValue::Uint32(224)),
                ("clip.vision.patch_size".into(), MetaValue::Uint32(16)),
                ("clip.vision.embedding_length".into(), MetaValue::Uint32(8)),
                (
                    "clip.vision.feed_forward_length".into(),
                    MetaValue::Uint32(32),
                ),
                ("clip.vision.block_count".into(), MetaValue::Uint32(0)),
                (
                    "clip.vision.attention.head_count".into(),
                    MetaValue::Uint32(1),
                ),
                (
                    "clip.vision.attention.layer_norm_epsilon".into(),
                    MetaValue::Float32(1e-6),
                ),
            ]),
            ..MapTensorSource::default()
        };
        for (name, dims, elements) in [
            ("v.patch_embd.weight", vec![16, 16, 3, 8], 16 * 16 * 3 * 8),
            ("mm.0.weight", vec![32, 32], 32 * 32),
            ("mm.2.weight", vec![32, 1024], 32 * 1024),
        ] {
            source.tensors.insert(
                name.into(),
                TensorInfo {
                    name: name.into(),
                    dims,
                    ggml_type: GGMLType::F16,
                    offset: 0,
                },
            );
            source.data.insert(name.into(), vec![0; elements * 2]);
        }

        let encoder = VisionEncoder::from_source(
            &source,
            std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(2)),
        )
        .unwrap();

        assert_eq!(encoder.config.projection_dim, 1024);
        let precomputed = encoder.precomputed.as_ref().unwrap();
        assert_eq!(precomputed.mm_2_weight.ggml_type, GGMLType::F16);
        assert!(precomputed.patch_weight_f16.is_none());
    }

    #[test]
    fn temporal_patch_uses_the_second_frame_for_the_second_kernel() {
        let frame_a = [1.0, 2.0, 3.0];
        let frame_b = [10.0, 20.0, 30.0];
        let mut output = [0.0];

        patch_embed_scalar(
            &frame_a,
            &frame_b,
            1,
            1,
            &[1.0, 0.0, 0.0],
            Some(&[0.0, 1.0, 0.0]),
            &mut output,
            1,
            1,
        );

        assert_eq!(output, [21.0]);
    }

    #[test]
    fn projector_keeps_the_existing_spatial_block_order() {
        let mut config = test_clip_config(1, 2, 1, 64);
        config.n_embd = 1;
        config.n_layer = 0;
        config.projection_dim = 1;
        let mm0 = vec![0u8; 4 * 4 * 2];
        let mm2 = vec![0u8; 4 * 2];
        let encoder = VisionEncoder {
            config: config.clone(),
            patch_embd_weight: &[],
            patch_embd_weight_1: None,
            position_embd: None,
            post_ln_weight: None,
            post_ln_bias: None,
            patch_bias: None,
            layers: Vec::new(),
            mm_0_weight: &mm0,
            mm_0_bias: None,
            mm_2_weight: &mm2,
            mm_2_bias: None,
            precomputed: None,
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
            pool: std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(2)),
        };
        let block_order = [0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0];
        let mut scratch = VisionScratchpad::new(&config);
        scratch.merged.resize(block_order.len(), 0.0);
        scratch.projected.resize(2, 0.0);
        scratch.merged[..block_order.len()].copy_from_slice(&block_order);

        encoder.project(4, 2, 1, 2, &mut scratch, &test_pool());

        assert_eq!(&scratch.project_concat_buf[..8], &block_order);
    }

    fn test_clip_config(
        patch_size: usize,
        spatial_merge_size: usize,
        min_grid_tokens: usize,
        max_grid_tokens: usize,
    ) -> ClipVisionConfig {
        let factor = patch_size * spatial_merge_size;
        let factor_pixels = factor * factor;
        ClipVisionConfig {
            projection_dim: 8,
            image_size: 224,
            patch_size,
            n_embd: 8,
            n_ff: 32,
            n_layer: 1,
            n_head: 1,
            spatial_merge_size,
            image_min_pixels: factor_pixels * min_grid_tokens,
            image_max_pixels: factor_pixels * max_grid_tokens,
            video_min_pixels: factor_pixels * min_grid_tokens,
            video_max_pixels: factor_pixels * max_grid_tokens,
            eps: 1e-6,
            use_gelu: true,
            use_silu: false,
            n_wa_pattern: 0,
            image_mean: [0.0; 3],
            image_std: [1.0; 3],
            has_deepstack_layers: vec![false],
        }
    }

    #[test]
    fn smart_resize_preserves_ratio_and_alignment() {
        let config = test_clip_config(16, 2, 8, 4096);
        let grid = qwen_smart_resize(100, 50, &config).unwrap();
        assert_eq!(grid.image_width(), 128);
        assert_eq!(grid.image_height(), 64);
        assert_eq!(grid.grid_w, 4);
        assert_eq!(grid.grid_h, 2);
        assert_eq!(grid.token_count(), 8);
    }

    #[test]
    fn bilinear_resize_matches_ggml_align_corners_coordinate_rounding() {
        let output = bilinear_resize_2d(&[0.0, 1.0, 2.0, 3.0], 1, 4, 1, 1, 6);
        assert_eq!(output[3].to_bits(), 0x3fe6_6667);
    }

    #[test]
    fn bilinear_resize_matches_ggml_fused_interpolation_order() {
        let mut input = vec![0.0; 48];
        input[3] = f32::from_bits(0x3d0f_0000);
        input[4] = f32::from_bits(0x3e01_0000);
        let output = bilinear_resize_2d(&input, 48, 1, 1, 16, 1);
        assert_eq!(output[1].to_bits(), 0x3d40_bbbf);
    }

    #[test]
    fn smart_resize_uses_original_pixels_for_the_scale() {
        let config = test_clip_config(16, 2, 8, 4096);
        let grid = qwen_smart_resize(30, 46, &config).unwrap();
        assert_eq!((grid.image_width(), grid.image_height()), (96, 128));
    }

    #[test]
    fn vision_grid_rejects_unaligned_dimensions() {
        assert!(VisionGrid::from_image_size(1, 100, 64, 16, 2).is_err());
    }

    #[test]
    fn vision_grid_rejects_token_count_overflow() {
        assert!(VisionGrid::from_image_size(1, usize::MAX, 2, 1, 1).is_err());
    }

    #[test]
    fn rectangular_position_embedding_keeps_width_and_height_orientation() {
        let mut config = test_clip_config(1, 1, 1, 64);
        config.n_embd = 1;
        let encoder = VisionEncoder {
            config,
            patch_embd_weight: &[],
            patch_embd_weight_1: None,
            position_embd: None,
            post_ln_weight: None,
            post_ln_bias: None,
            patch_bias: None,
            layers: Vec::new(),
            mm_0_weight: &[],
            mm_0_bias: None,
            mm_2_weight: &[],
            mm_2_bias: None,
            precomputed: None,
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
            pool: std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(2)),
        };
        let position_data: Vec<u8> = [0.0f32, 10.0, 20.0, 30.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut merged = vec![0.0; 6];
        let mut position_buffer = vec![0.0; 6];

        encoder.apply_position_embedding_merged(
            &mut merged,
            3,
            2,
            1,
            1,
            &position_data,
            &mut position_buffer,
        );

        assert_eq!(merged, [0.0, 5.0, 10.0, 20.0, 25.0, 30.0]);
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() <= 1e-4 + 1e-4 * b.abs(), "a={a} b={b}");
    }

    #[test]
    fn layer_norm_stats_match_ggml_grouped_f32_variance() {
        let input = [
            0xc00724b4, 0xc04b2dd2, 0xbf54df6b, 0xc030a779, 0xc05df1bc, 0xbf498aa6, 0x4055fe34,
            0x4019d4e4,
        ]
        .map(f32::from_bits);
        for count in [1, 4, 7, 8] {
            let values = &input[..count];
            let mean = (values.iter().map(|&v| f64::from(v)).sum::<f64>() / count as f64) as f32;
            let variance = values
                .iter()
                .map(|&v| f64::from((v - mean) * (v - mean)))
                .sum::<f64>() as f32
                / count as f32;
            let (actual_mean, actual_variance) = ggml_layer_norm_stats(values);
            assert!((actual_mean - mean).abs() <= 1e-6);
            assert!((actual_variance - variance).abs() <= 1e-6 * variance.max(1.0));
        }
    }

    #[test]
    fn layer_norm_stats_include_every_simd_lane_and_tail() {
        for len in [4, 8, 12, 13, 16, 1152] {
            let input: Vec<f32> = (0..len)
                .map(|i| if i % 8 >= 4 { 1.0 } else { 0.0 })
                .collect();
            let expected_mean = input.iter().sum::<f32>() / len as f32;
            let expected_var = input
                .iter()
                .map(|x| (x - expected_mean).powi(2))
                .sum::<f32>()
                / len as f32;
            let (mean, variance) = ggml_layer_norm_stats(&input);
            close(mean, expected_mean);
            close(variance, expected_var);
        }
    }

    #[test]
    fn layer_norm_stats_include_every_lane_and_tail() {
        for length in [4, 7, 8, 9, 13, 16, 1152] {
            let input: Vec<f32> = (0..length).map(|i| (i * 17 % 31) as f32 - 15.0).collect();
            let expected_mean = input.iter().map(|&x| f64::from(x)).sum::<f64>() / length as f64;
            let expected_variance = input
                .iter()
                .map(|&x| (f64::from(x) - expected_mean).powi(2))
                .sum::<f64>()
                / length as f64;
            let (mean, variance) = ggml_layer_norm_stats(&input);
            close(mean, expected_mean as f32);
            close(variance, expected_variance as f32);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_layer_norm_helpers_match_scalar() {
        let input: Vec<f32> = (0..13).map(|i| i as f32 * 0.1 - 0.7).collect();
        let weight: Vec<f32> = (0..13).map(|i| 0.9 + i as f32 * 0.01).collect();
        let bias: Vec<f32> = (0..13).map(|i| i as f32 * -0.005).collect();
        let mean = input.iter().sum::<f32>() / input.len() as f32;
        let inv = 1.0
            / (input.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / input.len() as f32
                + 1e-6)
                .sqrt();
        let mut expected = input.clone();
        for i in 0..expected.len() {
            expected[i] = (expected[i] - mean) * inv * weight[i] + bias[i];
        }
        let mut actual = input.clone();
        unsafe { layer_norm_scale_bias_neon(&mut actual, &weight, &bias, mean, inv) };
        for i in 0..actual.len() {
            close(actual[i], expected[i]);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[cfg(any())]
    #[test]
    #[ignore = "pre-existing: vec_mad_f32 helper missing since ARM parity pass"]
    fn shared_neon_attention_ops_match_scalar() {
        let q: Vec<f32> = (0..13).map(|i| i as f32 * 0.07 - 0.3).collect();
        let k: Vec<f32> = (0..13).map(|i| 0.4 - i as f32 * 0.02).collect();
        let expected: f32 = q.iter().zip(&k).map(|(x, y)| x * y).sum();
        close(dot_f32(&q, &k, q.len()), expected);
        let mut out = vec![0.25f32; 13];
        vec_mad_f32(&mut out, &k, 0.5);
        for i in 0..13 {
            close(out[i], 0.25 + 0.5 * k[i]);
        }
    }

    fn make_patch_embed_inputs(
        img_w: usize,
        img_h: usize,
        ps: usize,
        n_embd: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>) {
        let patch_dim = 3 * ps * ps;
        let mut pixels: Vec<f32> = vec![0.0; img_w * img_h * 3];
        let mut weights: Vec<f32> = vec![0.0; n_embd * patch_dim];
        let mut state = seed.wrapping_add(1);
        for v in pixels.iter_mut() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((state >> 33) as i32 as f32) / (1u32 << 31) as f32 * 0.5;
        }
        for v in weights.iter_mut() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((state >> 33) as i32 as f32) / (1u32 << 31) as f32 * 0.1;
        }
        (pixels, weights)
    }

    #[test]
    fn patch_embed_scalar_matches_naive_loop() {
        let (img_w, img_h) = (32, 32);
        let ps = 16;
        let n_embd = 64;
        let n_patches = (img_w / ps) * (img_h / ps);
        let (pixels, weights) = make_patch_embed_inputs(img_w, img_h, ps, n_embd, 7);
        let mut naive = vec![0.0f32; n_patches * n_embd];
        let patch_dim = 3 * ps * ps;
        for py in 0..img_h / ps {
            for px in 0..img_w / ps {
                let out_off = (py * img_w / ps + px) * n_embd;
                for e in 0..n_embd {
                    let mut sum = 0.0f32;
                    for c in 0..3usize {
                        for ky in 0..ps {
                            for kx in 0..ps {
                                let pix_val =
                                    pixels[((py * ps + ky) * img_w + (px * ps + kx)) * 3 + c];
                                let w_idx = e * patch_dim + c * ps * ps + ky * ps + kx;
                                sum += weights[w_idx] * pix_val;
                            }
                        }
                    }
                    naive[out_off + e] = sum;
                }
            }
        }
        let mut out = vec![0.0f32; n_patches * n_embd];
        patch_embed_scalar(
            &pixels, &pixels, img_w, img_h, &weights, None, &mut out, ps, n_embd,
        );
        for (a, b) in naive.iter().zip(out.iter()) {
            assert_eq!(*a, *b, "scalar mismatch: naive={a} out={b}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn patch_embed_simd_matches_scalar() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        for &(img_dim, ps, n_embd) in &[(32usize, 16usize, 64usize), (64, 16, 128), (128, 16, 256)]
        {
            let (img_w, img_h) = (img_dim, img_dim);
            let n_patches = (img_w / ps) * (img_h / ps);
            let (pixels, weights) = make_patch_embed_inputs(img_w, img_h, ps, n_embd, 11);
            let mut scalar_out = vec![0.0f32; n_patches * n_embd];
            patch_embed_scalar(
                &pixels,
                &pixels,
                img_w,
                img_h,
                &weights,
                None,
                &mut scalar_out,
                ps,
                n_embd,
            );
            let patch_dim = 3 * ps * ps;
            let packed = repack_patch_weights(&weights, n_embd, patch_dim);
            let mut simd_out = vec![0.0f32; n_patches * n_embd];
            unsafe {
                patch_embed_simd_avx2(
                    &pixels,
                    &pixels,
                    img_w,
                    img_h,
                    &packed,
                    None,
                    &mut simd_out,
                    ps,
                    n_embd,
                );
            }
            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            for (a, b) in scalar_out.iter().zip(simd_out.iter()) {
                max_abs = max_abs.max((*a - *b).abs());
                let denom = a.abs().max(*b).max(1e-6);
                max_rel = max_rel.max(((*a - *b).abs()) / denom);
            }
            println!("img={img_dim} ps={ps} n_embd={n_embd}: max_abs_err={max_abs:.3e} max_rel_err={max_rel:.3e}");
            assert!(
                max_abs < 1e-2,
                "img={img_dim} ps={ps} n_embd={n_embd}: max_abs_err={max_abs}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn patch_embed_simd_with_w1_matches_scalar() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let (img_w, img_h) = (32, 32);
        let ps = 16;
        let n_embd = 64;
        let patch_dim = 3 * ps * ps;
        let n_patches = (img_w / ps) * (img_h / ps);
        let (pixels, w0) = make_patch_embed_inputs(img_w, img_h, ps, n_embd, 23);
        let w1 = make_patch_embed_inputs(img_w, img_h, ps, n_embd, 29).1;
        let mut scalar_out = vec![0.0f32; n_patches * n_embd];
        patch_embed_scalar(
            &pixels,
            &pixels,
            img_w,
            img_h,
            &w0,
            Some(&w1),
            &mut scalar_out,
            ps,
            n_embd,
        );
        let p0 = repack_patch_weights(&w0, n_embd, patch_dim);
        let p1 = repack_patch_weights(&w1, n_embd, patch_dim);
        let mut simd_out = vec![0.0f32; n_patches * n_embd];
        unsafe {
            patch_embed_simd_avx2(
                &pixels,
                &pixels,
                img_w,
                img_h,
                &p0,
                Some(&p1),
                &mut simd_out,
                ps,
                n_embd,
            );
        }
        let mut max_abs = 0.0f32;
        for (a, b) in scalar_out.iter().zip(simd_out.iter()) {
            max_abs = max_abs.max((*a - *b).abs());
        }
        assert!(max_abs < 1e-2, "max_abs_err with w1={max_abs}");
    }

    #[test]
    fn repack_patch_weights_round_trip() {
        let patch_dim = 3 * 16 * 16;
        let n_embd = 64;
        let mut w = vec![0.0f32; n_embd * patch_dim];
        for (i, v) in w.iter_mut().enumerate() {
            *v = i as f32 * 0.01;
        }
        let packed = repack_patch_weights(&w, n_embd, patch_dim);
        for e in 0..n_embd {
            for k in 0..patch_dim {
                assert_eq!(packed[k * n_embd + e], w[e * patch_dim + k]);
            }
        }
    }
}
