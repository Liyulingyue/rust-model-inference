//! NaViT SigLIP and the 64-query cross-attention resampler.
use super::WIDTH;
use crate::core::tensor::{GGMLType, TensorSource};
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::nn::{attention_on_cpu, layer_norm_rows, load_float_values, AttentionSpec, Linear};
use crate::ComputePool;
use std::sync::Arc;

const D: usize = 1152;
const PATCH: usize = 14;
const SIDE: usize = 70;

pub(super) struct Encoder<'a> {
    pub(super) source: &'a dyn TensorSource,
    pub(super) pool: &'a Arc<ComputePool>,
}

impl Encoder<'_> {
    pub(super) fn norm(
        &self,
        name: &str,
        x: &[f32],
        d: usize,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        let param =
            |suffix| load_float_values(self.source, &format!("{name}.{suffix}"), &[d as u64]);
        layer_norm_rows(
            x,
            x.len() / d,
            Some(&param("weight")?),
            Some(&param("bias")?),
            eps,
        )
    }

    pub(super) fn project(
        &self,
        name: &str,
        x: &[f32],
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Vec<f32>, String> {
        let linear = Linear::from_source(
            self.source,
            &format!("{name}.weight"),
            bias.then(|| format!("{name}.bias")).as_deref(),
            input,
            output,
        )?;
        self.forward(&linear, x)
    }

    pub(super) fn forward(&self, linear: &Linear<'_>, x: &[f32]) -> Result<Vec<f32>, String> {
        let rows = x.len() / linear.n_in();
        let policy = crate::compute::ComputePolicy::legacy();
        if policy == crate::compute::ComputePolicy::Cpu {
            return linear.forward(self.pool, x, rows);
        }
        // Keep activations in F32 for the F16 towers. The default F16
        // activation binding selects a CPU-only reduction on strict Vulkan.
        let mut executor = crate::compute::linear::LinearExecutor::new(
            policy,
            vec![linear.weight_only_binding()],
            rows,
            self.pool.clone(),
        )
        .map_err(|e| e.to_string())?;
        Linear::forward_group([linear], &mut executor, x, rows).map(|[out]| out)
    }

    fn attention(
        &self,
        name: &str,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        width: usize,
        heads: usize,
    ) -> Result<Vec<f32>, String> {
        let dim = width / heads;
        let project =
            |suffix: &str, x| self.project(&format!("{name}{suffix}"), x, width, width, true);
        let mixed = attention_on_cpu(
            &project("q", q)?,
            &project("k", k)?,
            &project("v", v)?,
            AttentionSpec {
                query_tokens: q.len() / width,
                key_tokens: k.len() / width,
                query_heads: heads,
                key_value_heads: heads,
                head_dim: dim,
                causal: false,
                scale: (dim as f32).sqrt().recip(),
            },
        )?;
        project("out", &mixed)
    }

    fn tower(&self, tile: &image::RgbImage, w: usize, h: usize) -> Result<Vec<f32>, String> {
        let mut patches = Vec::with_capacity(w * h * PATCH * PATCH * 3);
        let mut positions = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    for py in y * PATCH..(y + 1) * PATCH {
                        for px in x * PATCH..(x + 1) * PATCH {
                            patches
                                .push(tile.get_pixel(px as u32, py as u32)[c] as f32 / 127.5 - 1.);
                        }
                    }
                }
                // NaViT buckets fractional coordinates into its learned 70x70 grid.
                let id = y * SIDE / h * SIDE + x * SIDE / w;
                positions.push(id);
            }
        }
        let name = "v.patch_embd.weight";
        let info = self
            .source
            .tensor_info(name)
            .ok_or("missing MiniCPM patch weights")?;
        if info.dims != [14, 14, 3, D as u64]
            || !matches!(info.ggml_type, GGMLType::F16 | GGMLType::F32)
        {
            return Err("Invalid MiniCPM-o patch convolution".into());
        }
        let data = self.source.tensor_slice(name).ok_or("missing patch data")?;
        if Some(data.len() as u64) != info.checked_nbytes() {
            return Err("Invalid patch data length".into());
        }
        let mut weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            data,
            info.ggml_type,
            3 * PATCH * PATCH,
            D,
        ));
        weight.n_in = 3 * PATCH * PATCH;
        weight.n_out = D;
        let patch = Linear::from_weight(
            weight,
            Some(load_float_values(
                self.source,
                "v.patch_embd.bias",
                &[D as u64],
            )?),
        )?;
        let mut x = self.forward(&patch, &patches)?;
        let table = load_float_values(self.source, "v.position_embd.weight", &[D as u64, 4900])?;
        for (row, id) in x.chunks_exact_mut(D).zip(positions) {
            crate::ops::vec_add_into(&table[id * D..(id + 1) * D], row);
        }
        for layer in 0..27 {
            let p = format!("v.blk.{layer}");
            let a = self.norm(&format!("{p}.ln1"), &x, D, 1e-6)?;
            let update = self.attention(&format!("{p}.attn_"), &a, &a, &a, D, 16)?;
            crate::ops::vec_add_into(&update, &mut x);
            let b = self.norm(&format!("{p}.ln2"), &x, D, 1e-6)?;
            // The OpenBMB converter names the expanding matrix ffn_down.
            let mut ff = self.project(&format!("{p}.ffn_down"), &b, D, 4304, true)?;
            crate::ops::gelu_inplace(&mut ff);
            let update = self.project(&format!("{p}.ffn_up"), &ff, 4304, D, true)?;
            crate::ops::vec_add_into(&update, &mut x);
        }
        self.norm("v.post_ln", &x, D, 1e-6)
    }

    fn resample(&self, hidden: &[f32], w: usize) -> Result<Vec<f32>, String> {
        let query = load_float_values(self.source, "resampler.query", &[WIDTH as u64, 64])?;
        let q = self.norm("resampler.ln_q", &query, WIDTH, 1e-6)?;
        let kv = self.project("resampler.kv", hidden, D, WIDTH, false)?;
        let v = self.norm("resampler.ln_kv", &kv, WIDTH, 1e-6)?;
        let mut k = v.clone();
        let positions =
            load_float_values(self.source, "resampler.pos_embed_k", &[WIDTH as u64, 4900])?;
        for (i, row) in k.chunks_exact_mut(WIDTH).enumerate() {
            let id = i / w * SIDE + i % w;
            crate::ops::vec_add_into(&positions[id * WIDTH..(id + 1) * WIDTH], row);
        }
        let out = self.attention("resampler.attn.", &q, &k, &v, WIDTH, 32)?;
        let out = self.norm("resampler.ln_post", &out, WIDTH, 1e-6)?;
        self.project("resampler.proj", &out, WIDTH, WIDTH, false)
    }
}

pub(super) fn encode(
    source: &dyn TensorSource,
    tile: &image::RgbImage,
    pool: &Arc<ComputePool>,
) -> Result<Vec<f32>, String> {
    let (w, h) = (
        tile.width() as usize / PATCH,
        tile.height() as usize / PATCH,
    );
    if w == 0 || h == 0 || w > SIDE || h > SIDE || w * h > 2048 {
        return Err("MiniCPM-o tile exceeds the learned position grid".into());
    }
    let encoder = Encoder { source, pool };
    encoder.resample(&encoder.tower(tile, w, h)?, w)
}
