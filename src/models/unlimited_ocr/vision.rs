#[cfg(feature = "parity-trace")]
use super::trace;
use super::{linear, vector, HIDDEN};
use crate::compute::{linear::LinearExecutor, ComputePolicy};
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::nn::{layer_norm_rows, load_float_values, Linear};
use crate::{ComputePool, GGMLType, TensorSource};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

const SAM_FFN_BATCH_ROWS: usize = 1024;

pub(super) fn preprocess(path: &Path) -> Result<Vec<f32>, String> {
    let image = image::open(path).map_err(|e| format!("Read OCR page {}: {e}", path.display()))?;
    preprocess_image(image)
}

pub(super) fn preprocess_bytes(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let image = image::load_from_memory(bytes).map_err(|e| format!("Read OCR page: {e}"))?;
    preprocess_image(image)
}

fn preprocess_image(image: image::DynamicImage) -> Result<Vec<f32>, String> {
    if !matches!(
        image.color(),
        image::ColorType::L8
            | image::ColorType::La8
            | image::ColorType::Rgb8
            | image::ColorType::Rgba8
    ) {
        return Err(
            "Unlimited-OCR requires 8-bit page images (convert higher bit depths explicitly)"
                .into(),
        );
    }
    letterbox(image.to_rgb8(), 1024)
}

pub(in crate::models) fn letterbox(
    image: image::RgbImage,
    side: usize,
) -> Result<Vec<f32>, String> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let (nw, nh) = if w > h {
        (
            side,
            ((h as f64 * side as f64 / w as f64).round_ties_even() as usize).max(1),
        )
    } else {
        (
            ((w as f64 * side as f64 / h as f64).round_ties_even() as usize).max(1),
            side,
        )
    };
    let resized =
        crate::models::gemma4::vision::resize_bicubic_pillow(image.as_raw(), w, h, nw, nh)?;
    let mut padded = vec![127_u8; side * side * 3];
    // Pillow ImageOps.pad centers odd margins with Python's ties-to-even round.
    let left = ((side - nw) as f64 / 2.0).round_ties_even() as usize;
    let top = ((side - nh) as f64 / 2.0).round_ties_even() as usize;
    for y in 0..nh {
        let dst = ((top + y) * side + left) * 3;
        padded[dst..dst + nw * 3].copy_from_slice(&resized[y * nw * 3..(y + 1) * nw * 3]);
    }
    Ok(padded
        .into_iter()
        .map(|p| half::bf16::from_f32((p as f32 / 255.0 - 0.5) / 0.5).to_f32())
        .collect())
}
struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}
impl Norm {
    fn load(s: &dyn TensorSource, p: &str, d: usize, eps: f32) -> Result<Self, String> {
        Ok(Self {
            weight: vector(s, &format!("{p}.weight"), d)?,
            bias: vector(s, &format!("{p}.bias"), d)?,
            eps,
        })
    }
    fn forward(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        layer_norm_rows(
            x,
            x.len() / self.weight.len(),
            Some(&self.weight),
            Some(&self.bias),
            self.eps,
        )
    }
}
struct Conv<'a> {
    linear: Linear<'a>,
    cin: usize,
    k: usize,
    stride: usize,
    pad: usize,
}
impl<'a> Conv<'a> {
    fn load(
        s: &'a dyn TensorSource,
        p: &str,
        cin: usize,
        cout: usize,
        k: usize,
        stride: usize,
        pad: usize,
        bias: bool,
    ) -> Result<Self, String> {
        let name = format!("{p}.weight");
        let info = s
            .tensor_info(&name)
            .ok_or_else(|| format!("Missing {name}"))?;
        if info.dims != [k as u64, k as u64, cin as u64, cout as u64]
            || !matches!(
                info.ggml_type,
                GGMLType::BF16 | GGMLType::F16 | GGMLType::F32
            )
        {
            return Err(format!("Invalid OCR convolution {name}"));
        }
        let bytes = s
            .tensor_slice(&name)
            .ok_or_else(|| format!("Missing {name} bytes"))?;
        if info.checked_nbytes() != Some(bytes.len() as u64) {
            return Err(format!("Invalid OCR convolution storage {name}"));
        }
        let mut weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            bytes,
            info.ggml_type,
            cin * k * k,
            cout,
        ));
        weight.n_in = cin * k * k;
        weight.n_out = cout;
        Ok(Self {
            linear: Linear::from_weight(
                weight,
                if bias {
                    Some(vector(s, &format!("{p}.bias"), cout)?)
                } else {
                    None
                },
            )?,
            cin,
            k,
            stride,
            pad,
        })
    }
    fn forward(
        &self,
        pool: &ComputePool,
        x: &[f32],
        side: usize,
    ) -> Result<(Vec<f32>, usize), String> {
        if x.len() != side * side * self.cin || side + 2 * self.pad < self.k {
            return Err("Invalid OCR convolution input".into());
        }
        let out = (side + 2 * self.pad - self.k) / self.stride + 1;
        let width = self.cin * self.k * self.k;
        let mut patches = vec![0.0; out * out * width];
        patches
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(row, patch)| {
                for c in 0..self.cin {
                    for ky in 0..self.k {
                        for kx in 0..self.k {
                            let y = (row / out * self.stride + ky) as isize - self.pad as isize;
                            let xx = (row % out * self.stride + kx) as isize - self.pad as isize;
                            if y >= 0 && xx >= 0 && y < side as isize && xx < side as isize {
                                patch[(c * self.k + ky) * self.k + kx] =
                                    x[(y as usize * side + xx as usize) * self.cin + c];
                            }
                        }
                    }
                }
            });
        Ok((
            self.linear.forward_verified(pool, &patches, out * out)?,
            out,
        ))
    }
}
struct Block<'a> {
    n1: Norm,
    n2: Norm,
    qkv: Linear<'a>,
    proj: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
    rel_h: Vec<f32>,
    rel_w: Vec<f32>,
    window: usize,
}

pub(in crate::models) struct Vision<'a> {
    pixel_side: usize,
    patch: Conv<'a>,
    sam_pos: Vec<f32>,
    sam: Vec<Block<'a>>,
    neck0: Conv<'a>,
    neck1: Norm,
    neck2: Conv<'a>,
    neck3: Norm,
    net2: Conv<'a>,
    net3: Conv<'a>,
    cls: Vec<f32>,
    clip_pos: Vec<f32>,
    pre: Norm,
    clip: Vec<Block<'a>>,
    projector: Linear<'a>,
    newline: Vec<f32>,
    separator: Vec<f32>,
}
impl<'a> Vision<'a> {
    pub fn load(s: &'a dyn TensorSource) -> Result<Self, String> {
        Self::load_at(s, 1024)
    }

    pub(in crate::models) fn load_at(
        s: &'a dyn TensorSource,
        pixel_side: usize,
    ) -> Result<Self, String> {
        if !matches!(pixel_side, 1024 | 2048) {
            return Err("DeepEncoder requires a 1024px or 2048px global view".into());
        }
        let sam_side = pixel_side / 16;
        let ids = "model.vision_model.embeddings.position_ids";
        // The SVG checkpoint leaves the arange buffer to the official model constructor.
        if let Some(info) = s.tensor_info(ids) {
            let bytes = s
                .tensor_slice(ids)
                .ok_or_else(|| format!("Missing {ids} bytes"))?;
            if info.dims != [257, 1]
                || info.ggml_type != GGMLType::I64
                || bytes.len() != 257 * 8
                || bytes
                    .chunks_exact(8)
                    .enumerate()
                    .any(|(i, v)| i64::from_le_bytes(v.try_into().unwrap()) != i as i64)
            {
                let model = if pixel_side == 1024 {
                    "Unlimited-OCR"
                } else {
                    "Unlimited-SVG"
                };
                return Err(format!(
                    "{model} requires the original CLIP position_ids 0..256"
                ));
            }
        } else if pixel_side == 1024 {
            return Err(format!("Missing {ids}"));
        }
        let load_projection = |name: &str, input, output, bias| {
            let projection = linear(s, name, input, output, bias)?;
            // The SVG tower amplifies SAM errors from rounding packed-weight activations.
            Ok::<_, String>(if pixel_side == 2048 {
                projection.with_weight_only()
            } else {
                projection
            })
        };
        let mut sam = Vec::new();
        for i in 0..12 {
            let p = format!("model.sam_model.blocks.{i}");
            let global = [2, 5, 8, 11].contains(&i);
            let source_window = if global { 64 } else { 14 };
            let window = if global { sam_side } else { 14 };
            let relative_position = |axis| {
                let pos = load_float_values(
                    s,
                    &format!("{p}.attn.rel_pos_{axis}"),
                    &[64, (2 * source_window - 1) as u64],
                )?;
                Ok::<_, String>(resize_rel_pos(pos, 2 * window - 1))
            };
            sam.push(Block {
                n1: Norm::load(s, &format!("{p}.norm1"), 768, 1e-6)?,
                n2: Norm::load(s, &format!("{p}.norm2"), 768, 1e-6)?,
                qkv: load_projection(&format!("{p}.attn.qkv"), 768, 2304, true)?,
                proj: load_projection(&format!("{p}.attn.proj"), 768, 768, true)?,
                up: load_projection(&format!("{p}.mlp.lin1"), 768, 3072, true)?,
                down: load_projection(&format!("{p}.mlp.lin2"), 3072, 768, true)?,
                rel_h: relative_position("h")?,
                rel_w: relative_position("w")?,
                window,
            });
        }
        let mut clip = Vec::new();
        for i in 0..24 {
            let p = format!("model.vision_model.transformer.layers.{i}");
            clip.push(Block {
                n1: Norm::load(s, &format!("{p}.layer_norm1"), 1024, 1e-5)?,
                n2: Norm::load(s, &format!("{p}.layer_norm2"), 1024, 1e-5)?,
                qkv: load_projection(&format!("{p}.self_attn.qkv_proj"), 1024, 3072, true)?,
                proj: load_projection(&format!("{p}.self_attn.out_proj"), 1024, 1024, true)?,
                up: load_projection(&format!("{p}.mlp.fc1"), 1024, 4096, true)?,
                down: load_projection(&format!("{p}.mlp.fc2"), 4096, 1024, true)?,
                rel_h: Vec::new(),
                rel_w: Vec::new(),
                window: 0,
            });
        }
        let sam_pos = load_float_values(s, "model.sam_model.pos_embed", &[768, 64, 64, 1])?;
        let clip_pos = load_float_values(
            s,
            "model.vision_model.embeddings.position_embedding.weight",
            &[1024, 257],
        )?;
        let (sam_pos, clip_pos) = if pixel_side == 2048 {
            let mut clip = clip_pos[..1024].to_vec();
            clip.extend(resize_abs_pos_2x(&clip_pos[1024..], 16, 1024));
            (resize_abs_pos_2x(&sam_pos, 64, 768), clip)
        } else {
            (sam_pos, clip_pos)
        };
        Ok(Self {
            pixel_side,
            patch: Conv::load(
                s,
                "model.sam_model.patch_embed.proj",
                3,
                768,
                16,
                16,
                0,
                true,
            )?,
            sam_pos,
            sam,
            neck0: Conv::load(s, "model.sam_model.neck.0", 768, 256, 1, 1, 0, false)?,
            neck1: Norm::load(s, "model.sam_model.neck.1", 256, 1e-6)?,
            neck2: Conv::load(s, "model.sam_model.neck.2", 256, 256, 3, 1, 1, false)?,
            neck3: Norm::load(s, "model.sam_model.neck.3", 256, 1e-6)?,
            net2: Conv::load(s, "model.sam_model.net_2", 256, 512, 3, 2, 1, false)?,
            net3: Conv::load(s, "model.sam_model.net_3", 512, 1024, 3, 2, 1, false)?,
            cls: vector(s, "model.vision_model.embeddings.class_embedding", 1024)?,
            clip_pos,
            pre: Norm::load(s, "model.vision_model.pre_layrnorm", 1024, 1e-5)?,
            clip,
            projector: load_projection("model.projector.layers", 2048, HIDDEN, true)?,
            newline: vector(s, "model.image_newline", HIDDEN)?,
            separator: vector(s, "model.view_seperator", HIDDEN)?,
        })
    }
    fn trace(&self, name: &str, layer: Option<usize>, shape: &[usize], data: &[f32]) {
        #[cfg(feature = "parity-trace")]
        {
            let prefix = if self.pixel_side == 2048 {
                "usvg"
            } else {
                "uocr"
            };
            trace(&format!("{prefix}.{name}"), layer, shape, data);
        }
        #[cfg(not(feature = "parity-trace"))]
        let _ = (name, layer, shape, data);
    }

    pub fn encode(&self, pool: &ComputePool, pixels: &[f32]) -> Result<Vec<f32>, String> {
        self.encode_inner(pool, pixels, None)
    }

    pub(in crate::models) fn encode_with_sam_offload(
        &self,
        pool: &Arc<ComputePool>,
        pixels: &[f32],
        use_vulkan: bool,
    ) -> Result<Vec<f32>, String> {
        if use_vulkan {
            let bindings = self
                .sam
                .iter()
                .flat_map(|block| [block.up.binding(), block.down.binding()])
                .collect();
            let mut executor = LinearExecutor::new(
                ComputePolicy::Auto,
                bindings,
                SAM_FFN_BATCH_ROWS,
                Arc::clone(pool),
            )
            .map_err(|error| format!("SAM feed-forward executor: {error}"))?;
            if executor.uses_vulkan() {
                return self.encode_inner(pool, pixels, Some(&mut executor));
            }
        }
        let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
        self.encode(pool, pixels)
    }

    fn encode_inner<'m>(
        &'m self,
        pool: &ComputePool,
        pixels: &[f32],
        mut sam_ffn: Option<&mut LinearExecutor<'m, 'a>>,
    ) -> Result<Vec<f32>, String> {
        let mut cpu_scope = sam_ffn
            .is_some()
            .then(|| ComputePolicy::Cpu.enter_legacy_scope());
        let (mut x, side) = self.patch.forward(pool, pixels, self.pixel_side)?;
        debug_assert_eq!(side * 16, self.pixel_side);
        for (v, p) in x.iter_mut().zip(&self.sam_pos) {
            *v += p;
        }
        self.trace("sam_embed", None, &[side, side, 768], &x);
        let sam_tokens = side * side;
        for (i, b) in self.sam.iter().enumerate() {
            let norm = b.n1.forward(&x)?;
            let mut attended = vec![0.0; x.len()];
            let w = b.window;
            for wy in 0..side.div_ceil(w) {
                for wx in 0..side.div_ceil(w) {
                    let mut window = vec![0.0; w * w * 768];
                    for y in 0..w {
                        for xx in 0..w {
                            let gy = wy * w + y;
                            let gx = wx * w + xx;
                            if gy < side && gx < side {
                                window[(y * w + xx) * 768..(y * w + xx + 1) * 768].copy_from_slice(
                                    &norm[(gy * side + gx) * 768..(gy * side + gx + 1) * 768],
                                );
                            }
                        }
                    }
                    let qkv = b.qkv.forward_verified(pool, &window, w * w)?;
                    let attn = attention(&qkv, w * w, 12, Some((&b.rel_h, &b.rel_w, w)));
                    let values = b.proj.forward_verified(pool, &attn, w * w)?;
                    for y in 0..w {
                        for xx in 0..w {
                            let gy = wy * w + y;
                            let gx = wx * w + xx;
                            if gy < side && gx < side {
                                attended[(gy * side + gx) * 768..(gy * side + gx + 1) * 768]
                                    .copy_from_slice(
                                        &values[(y * w + xx) * 768..(y * w + xx + 1) * 768],
                                    );
                            }
                        }
                    }
                }
            }
            for (v, a) in x.iter_mut().zip(attended) {
                *v += a;
            }
            let norm = b.n2.forward(&x)?;
            if let Some(executor) = sam_ffn.as_deref_mut() {
                // The explicit executor needs to run outside the legacy CPU scope.
                drop(cpu_scope.take());
                add_device_sam_ffn(&b.up, &b.down, executor, &norm, &mut x)?;
                cpu_scope = Some(ComputePolicy::Cpu.enter_legacy_scope());
            } else {
                let mut up = b.up.forward_verified(pool, &norm, sam_tokens)?;
                crate::ops::gelu_erf_inplace(&mut up);
                let down = b.down.forward_verified(pool, &up, sam_tokens)?;
                for (v, d) in x.iter_mut().zip(down) {
                    *v += d;
                }
            }
            self.trace("sam_layer", Some(i), &[side, side, 768], &x);
        }
        let (x, _) = self.neck0.forward(pool, &x, side)?;
        let x = self.neck1.forward(&x)?;
        let (x, _) = self.neck2.forward(pool, &x, side)?;
        let x = self.neck3.forward(&x)?;
        let (x, side) = self.net2.forward(pool, &x, side)?;
        let (sam, side) = self.net3.forward(pool, &x, side)?;
        debug_assert_eq!(side * 64, self.pixel_side);
        self.trace("sam", None, &[side, side, 1024], &sam);
        let visual_tokens = side * side;
        let clip_tokens = visual_tokens + 1;
        let mut x = self.cls.clone();
        x.extend_from_slice(&sam);
        for (v, p) in x.iter_mut().zip(&self.clip_pos) {
            *v += p;
        }
        let mut x = self.pre.forward(&x)?;
        self.trace("clip_embed", None, &[clip_tokens, 1024], &x);
        for (i, b) in self.clip.iter().enumerate() {
            let norm = b.n1.forward(&x)?;
            let qkv = b.qkv.forward_verified(pool, &norm, clip_tokens)?;
            let attn = attention(&qkv, clip_tokens, 16, None);
            let projected = b.proj.forward_verified(pool, &attn, clip_tokens)?;
            for (v, a) in x.iter_mut().zip(projected) {
                *v += a;
            }
            let norm = b.n2.forward(&x)?;
            let mut up = b.up.forward_verified(pool, &norm, clip_tokens)?;
            for v in &mut up {
                *v *= 1.0 / (1.0 + (-1.702 * *v).exp());
            }
            let down = b.down.forward_verified(pool, &up, clip_tokens)?;
            for (v, a) in x.iter_mut().zip(down) {
                *v += a;
            }
            self.trace("clip_layer", Some(i), &[clip_tokens, 1024], &x);
        }
        let mut combined = Vec::with_capacity(visual_tokens * 2048);
        for (clip, sam) in x[1024..].chunks_exact(1024).zip(sam.chunks_exact(1024)) {
            combined.extend_from_slice(clip);
            combined.extend_from_slice(sam);
        }
        let projected = self
            .projector
            .forward_verified(pool, &combined, visual_tokens)?;
        let length = visual_tokens + side + 1;
        let mut result = Vec::with_capacity(length * HIDDEN);
        for row in projected.chunks_exact(side * HIDDEN) {
            result.extend_from_slice(row);
            result.extend_from_slice(&self.newline);
        }
        result.extend_from_slice(&self.separator);
        if result.iter().any(|v| !v.is_finite()) {
            let model = if self.pixel_side == 1024 {
                "Unlimited-OCR"
            } else {
                "Unlimited-SVG"
            };
            return Err(format!("Non-finite {model} visual features"));
        }
        self.trace("visual", None, &[length, HIDDEN], &result);
        Ok(result)
    }
}

fn add_device_sam_ffn<'a>(
    up: &Linear<'a>,
    down: &Linear<'a>,
    executor: &mut LinearExecutor<'_, 'a>,
    input: &[f32],
    residual: &mut [f32],
) -> Result<(), String> {
    let width = up.n_in();
    // The full 128 by 128 grid would need 192 MiB for the expanded activation.
    let chunk = executor.max_rows() * width;
    #[cfg(feature = "vulkan")]
    let mut device_output = Vec::new();
    for (input, residual) in input.chunks(chunk).zip(residual.chunks_mut(chunk)) {
        let rows = input.len() / width;
        #[cfg(feature = "vulkan")]
        if let Some(bias) = up.bias().filter(|_| executor.uses_vulkan()) {
            let id_for = |linear: &Linear<'a>| {
                executor
                    .id_for(linear.binding().weight)
                    .map_err(|e| e.to_string())
            };
            let ids = [id_for(up)?, id_for(down)?];
            device_output.resize(residual.len(), 0.0);
            if executor
                .try_run_gelu_ffn(ids, input, rows, bias, &mut device_output)
                .map_err(|e| e.to_string())?
            {
                if let Some(bias) = down.bias() {
                    for row in device_output.chunks_exact_mut(down.n_out()) {
                        crate::ops::vec_add_into(bias, row);
                    }
                }
                crate::ops::vec_add_into(&device_output, residual);
                continue;
            }
        }
        let [mut expanded] = Linear::forward_group([up], executor, input, rows)?;
        crate::ops::gelu_erf_inplace(&mut expanded);
        let [projected] = Linear::forward_group([down], executor, &expanded, rows)?;
        crate::ops::vec_add_into(&projected, residual);
    }
    Ok(())
}

fn resize_rel_pos(values: Vec<f32>, target: usize) -> Vec<f32> {
    let source = values.len() / 64;
    if source == target {
        return values;
    }
    let scale = source as f32 / target as f32;
    let mut result = Vec::with_capacity(target * 64);
    for row in 0..target {
        let at = ((row as f32 + 0.5) * scale - 0.5).clamp(0.0, (source - 1) as f32);
        let left = at.floor() as usize;
        let right = (left + 1).min(source - 1);
        let fraction = at - left as f32;
        for channel in 0..64 {
            result.push(
                (1.0 - fraction) * values[left * 64 + channel]
                    + fraction * values[right * 64 + channel],
            );
        }
    }
    result
}

// Antialiased, half-pixel bicubic interpolation clips and renormalizes the edge taps.
fn resize_abs_pos_2x(values: &[f32], side: usize, channels: usize) -> Vec<f32> {
    let target = 2 * side;
    let weights: Vec<_> = (0..target)
        .map(|index| {
            let center = (index as f32 + 0.5) * 0.5;
            let base = (center - 0.5).floor() as isize;
            let mut taps: Vec<_> = (base - 1..=base + 2)
                .filter(|&sample| sample >= 0 && sample < side as isize)
                .map(|sample| {
                    let x = (sample as f32 + 0.5 - center).abs();
                    let weight = if x < 1.0 {
                        (1.5 * x - 2.5) * x * x + 1.0
                    } else {
                        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
                    };
                    (sample as usize, weight)
                })
                .collect();
            let sum: f32 = taps.iter().map(|(_, weight)| weight).sum();
            for (_, weight) in &mut taps {
                *weight /= sum;
            }
            taps
        })
        .collect();
    let mut horizontal = vec![0.0; side * target * channels];
    for (y, row) in horizontal.chunks_exact_mut(target * channels).enumerate() {
        for (output, taps) in row.chunks_exact_mut(channels).zip(&weights) {
            for &(x, weight) in taps {
                let start = (y * side + x) * channels;
                crate::ops::vec_mad_f32(output, &values[start..start + channels], weight);
            }
        }
    }
    let mut out = vec![0.0; target * target * channels];
    for (output, taps) in out.chunks_exact_mut(target * channels).zip(&weights) {
        for &(y, weight) in taps {
            let start = y * target * channels;
            crate::ops::vec_mad_f32(
                output,
                &horizontal[start..start + target * channels],
                weight,
            );
        }
    }
    out
}
fn attention(
    qkv: &[f32],
    tokens: usize,
    heads: usize,
    rel: Option<(&[f32], &[f32], usize)>,
) -> Vec<f32> {
    let width = heads * 64;
    // A 128×128 SAM grid reuses each head's K/V across all queries. Pack those
    // rows together so the reduction does not revisit all other heads' cache lines.
    let packed = (tokens > 4096).then(|| {
        let mut keys = vec![0.0; tokens * width];
        let mut values = vec![0.0; tokens * width];
        for (row, qkv) in qkv.chunks_exact(3 * width).enumerate() {
            for head in 0..heads {
                let location = (head * tokens + row) * 64;
                let offset = width + head * 64;
                keys[location..location + 64].copy_from_slice(&qkv[offset..offset + 64]);
                values[location..location + 64]
                    .copy_from_slice(&qkv[offset + width..offset + width + 64]);
            }
        }
        (keys, values)
    });
    let mut out = vec![0.0; tokens * width];
    out.par_chunks_mut(64).enumerate().for_each(|(i, output)| {
        let row = i / heads;
        let head = i % heads;
        let qoff = row * width * 3 + head * 64;
        let query = &qkv[qoff..qoff + 64];
        let (mut rh, mut rw) = (Vec::new(), Vec::new());
        if let Some((h, w, side)) = rel {
            for k in 0..side {
                let ih = (row / side + side - 1 - k) * 64;
                let iw = (row % side + side - 1 - k) * 64;
                rh.push(crate::ops::dot_f32(query, &h[ih..ih + 64], 64));
                rw.push(crate::ops::dot_f32(query, &w[iw..iw + 64], 64));
            }
        }
        let (keys, key_base, key_stride) = match &packed {
            Some((keys, _)) => (keys.as_slice(), head * tokens * 64, 64),
            None => (qkv, width + head * 64, 3 * width),
        };
        let mut scores: Vec<_> = (0..tokens)
            .map(|key| {
                let koff = key_base + key * key_stride;
                let score = crate::ops::dot_f32(query, &keys[koff..koff + 64], 64) * 0.125;
                score + rel.map_or(0.0, |(_, _, side)| rh[key / side] + rw[key % side])
            })
            .collect();
        crate::ops::softmax_inplace(&mut scores);
        if let Some((_, values)) = &packed {
            crate::ops::attention_value_reduce(
                values, &scores, output, key_base, 64, 0, tokens, 64,
            );
        } else {
            for (key, p) in scores.into_iter().enumerate() {
                let voff = key * width * 3 + width * 2 + head * 64;
                for d in 0..64 {
                    output[d] += p * qkv[voff + d];
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;

    #[test]
    fn position_resize_matches_torch_antialias_and_half_pixel_boundaries() {
        let absolute = resize_abs_pos_2x(&[0., 1., 2., 3.], 2, 1);
        for (index, expected) in [
            (0, -0.26470587),
            (1, 0.03067226),
            (5, 0.62142855),
            (15, 3.2647059),
        ] {
            assert!((absolute[index] - expected).abs() < 1e-6);
        }
        let relative = resize_rel_pos([vec![0.; 64], vec![1.; 64]].concat(), 4);
        assert_eq!(
            relative
                .chunks_exact(64)
                .map(|row| row[0])
                .collect::<Vec<_>>(),
            [0., 0.25, 0.75, 1.]
        );
    }

    #[test]
    fn rejects_16_bit_images_instead_of_rescaling_pillow_integer_samples() {
        let image = image::ImageBuffer::from_pixel(2, 2, image::Luma([256_u16]));
        let path = std::env::temp_dir().join(format!("rmi-uocr-gray16-{}.png", std::process::id()));
        image.save(&path).unwrap();
        let error = preprocess(&path).unwrap_err();
        std::fs::remove_file(path).unwrap();
        assert!(error.contains("8-bit"));
    }

    #[test]
    fn normalized_pixels_match_official_pillow_and_bf16_input() {
        let image = image::RgbImage::from_fn(23, 17, |x, y| {
            image::Rgb([
                (x * 11 % 256) as u8,
                (y * 15 % 256) as u8,
                ((x * 7 + y * 13) % 256) as u8,
            ])
        });
        let path = std::env::temp_dir().join(format!("rmi-uocr-pixels-{}.png", std::process::id()));
        image.save(&path).unwrap();
        let pixels = preprocess(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let bytes: Vec<_> = pixels.iter().flat_map(|x| x.to_le_bytes()).collect();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/unlimited_ocr_oracle.json"
        ))
        .unwrap();
        assert_eq!(
            format!("{:x}", sha2::Sha256::digest(bytes)),
            fixture["pixel_sha256"].as_str().unwrap()
        );
    }

    #[test]
    fn convolution_uses_pytorch_channel_kernel_order_and_padding() {
        let values = [1_f32, 2., 3., 4., 10., 20., 30., 40.];
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        let weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(&bytes, GGMLType::F32, 8, 1));
        let conv = Conv {
            linear: Linear::from_weight(weight, Some(vec![0.5])).unwrap(),
            cin: 2,
            k: 2,
            stride: 1,
            pad: 1,
        };
        // NHWC: channel zero is 1..4; channel one is 5..8.
        let (out, side) = conv
            .forward(&ComputePool::new(1), &[1., 5., 2., 6., 3., 7., 4., 8.], 2)
            .unwrap();
        assert_eq!(side, 3);
        assert_eq!(out[0], 204.5);
        assert_eq!(out[4], 730.5);
        assert_eq!(out[8], 84.5);
        assert!(conv.forward(&ComputePool::new(1), &[], 2).is_err());
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn sam_device_ffn_preserves_bias_and_the_final_partial_batch() {
        let f32_bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let up_bytes = f32_bytes(&[1., 0., 0., 1., 1., 1., -1., 1.]);
        let down_bytes = f32_bytes(&[1., 0., -0.5, 0.75, 0., 1., 0.5, -0.25]);
        let up_bias = [0.5, -0.25, 0.125, -0.5];
        let up = Linear::from_weight(
            Weight::from_quantized(QuantizedTensor::from_bytes(&up_bytes, GGMLType::F32, 2, 4)),
            Some(up_bias.to_vec()),
        )
        .unwrap();
        let down = Linear::from_weight(
            Weight::from_quantized(QuantizedTensor::from_bytes(
                &down_bytes,
                GGMLType::F32,
                4,
                2,
            )),
            Some(vec![0.25, -0.125]),
        )
        .unwrap();
        let mut executor = LinearExecutor::new(
            ComputePolicy::Vulkan,
            vec![up.binding(), down.binding()],
            2,
            Arc::new(ComputePool::new(1)),
        )
        .unwrap();
        let context = executor.vulkan_context().unwrap();
        let before = context.compute_stats();
        let input = [1., -1., 0., 2., -1., 0.];
        let mut residual = [2., -1., 2., -1., 2., -1.];
        add_device_sam_ffn(&up, &down, &mut executor, &input, &mut residual).unwrap();
        let stats = context.compute_stats().since(before);
        assert_eq!(stats.submissions - stats.transfer_submissions, 2);
        assert_eq!(
            stats.host_write_bytes,
            (std::mem::size_of_val(&input) + 2 * std::mem::size_of_val(&up_bias)) as u64
        );
        assert_eq!(
            stats.host_read_bytes,
            std::mem::size_of_val(&residual) as u64
        );
        for (actual, expected) in residual.into_iter().zip([
            3.603_787_4,
            -1.218_822_5,
            2.600_916,
            1.249_606_3,
            2.438_499,
            -1.395_225_5,
        ]) {
            assert!((actual - expected).abs() < 5e-6, "{actual} vs {expected}");
        }
    }

    #[test]
    fn visual_attention_respects_qkv_layout_and_relative_position() {
        let mut qkv = vec![0.0; 4 * 192];
        for row in 0..4 {
            qkv[row * 192] = 1.0;
            qkv[row * 192 + 128] = (row + 1) as f32;
        }
        let mut rh = vec![0.0; 3 * 64];
        rh[64] = 2_f32.ln();
        let rw = vec![0.0; 3 * 64];
        let out = attention(&qkv, 4, 1, Some((&rh, &rw, 2)));
        // Same-row keys receive twice the probability of the other row.
        assert!((out[0] - 13.0 / 6.0).abs() < 1e-6);
        assert!((out[128] - 17.0 / 6.0).abs() < 1e-6);
    }
}
