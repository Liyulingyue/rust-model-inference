//! Inkling 2 text backbone for the mainline and legacy looped GGUF layouts.
mod device;
mod forward;
pub mod runtime;
mod tool_calls;

use crate::core::tensor::{load_f32_tensor, MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::GGMLType;
use std::sync::Arc;

pub const ARCH: &str = "inkling2_loop";
pub const LEGACY_ARCH: &str = "inkling2";

pub fn is_arch(arch: &str) -> bool {
    matches!(arch, ARCH | LEGACY_ARCH)
}

struct Config {
    width: usize,
    vocab: usize,
    context: usize,
    head_dim: usize,
    relative: usize,
    extent: usize,
    window: usize,
    taps: usize,
    block: usize,
    routes: usize,
    experts: usize,
    inner: usize,
    start: usize,
    end: usize,
    passes: usize,
    eps: f32,
    qk_clip: f32,
    rel_clip: f32,
    log_floor: usize,
    log_alpha: f32,
    beta: f32,
    up_beta: f32,
    route_scale: f32,
    softcap: f32,
}

struct Control<'a> {
    down: Weight<'a>,
    gain: Weight<'a>,
    forget: Weight<'a>,
}

struct Loop<'a> {
    queries: Vec<f32>,
    controls: Vec<Control<'a>>,
}

enum AttentionInput<'a> {
    Sliding(Vec<f32>),
    Full {
        norms: [Vec<f32>; 3],
        k_dynamic: Weight<'a>,
        v_dynamic: Weight<'a>,
    },
}

struct Layer<'a> {
    heads: usize,
    kv_heads: usize,
    input: AttentionInput<'a>,
    q: Weight<'a>,
    k: Weight<'a>,
    v: Weight<'a>,
    o: Weight<'a>,
    gate: Weight<'a>,
    relative: Weight<'a>,
    bias: Vec<f32>,
    sink: Weight<'a>,
    q_scale: Vec<f32>,
    r_scale: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    attn_conv: Vec<f32>,
    ffn_conv: Vec<f32>,
    attn_query: Vec<f32>,
    ffn_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Weight<'a>,
    route_bias: Vec<f32>,
    gate_up: Vec<Weight<'a>>,
    down: Vec<Weight<'a>>,
    gate_up_scale: Vec<f32>,
    down_scale: Vec<f32>,
    repeat: Option<Loop<'a>>,
}

pub(crate) struct Model<'a> {
    arch: &'static str,
    cfg: Config,
    layers: Vec<Layer<'a>>,
    embedding: Weight<'a>,
    embedding_norm: Vec<f32>,
    output: Weight<'a>,
    output_query: Vec<f32>,
    output_norm: Vec<f32>,
    pool: Arc<ComputePool>,
}

fn metadata<'a>(
    source: &'a dyn TensorSource,
    arch: &str,
    key: &str,
) -> Result<&'a MetaValue, String> {
    let key = format!("{arch}.{key}");
    source
        .metadata(&key)
        .ok_or_else(|| format!("Missing {key}"))
}

fn dimension(value: &MetaValue, key: &str) -> Result<usize, String> {
    value
        .to_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| (1..=u32::MAX as usize).contains(n))
        .ok_or_else(|| format!("Invalid Inkling 2 {key} dimension"))
}

fn dimensions(
    source: &dyn TensorSource,
    arch: &str,
    key: &str,
    count: usize,
) -> Result<Vec<usize>, String> {
    let value = metadata(source, arch, key)?;
    if let Some(arr) = value.to_arr() {
        if arr.len() != count {
            return Err(format!("Wrong number of values in {arch}.{key}"));
        }
        arr.iter().map(|v| dimension(v, key)).collect()
    } else {
        Ok(vec![dimension(value, key)?; count])
    }
}

/// The BF16 projection contract of one architecture.
///
/// `inkling2_loop` (Majorana 1) accumulates the projection in the wide F64
/// lanes, which the real-weight replay needed to stay inside the reference
/// tolerance. The legacy `inkling2` runtime keeps the F32 accumulation that
/// its validation record pinned against the reference trace
/// (`tools/oracle/inkling2/validation.md`), so the wide path stays opt-in
/// per architecture instead of moving the published legacy numbers.
fn bf16_kernel<'a>(arch: &str, bytes: &'a [u8]) -> crate::ops::kernel::bf16::BF16Kernel<'a> {
    if arch == ARCH {
        crate::ops::kernel::bf16::BF16Kernel::with_wide_accumulation(bytes)
    } else {
        crate::ops::kernel::bf16::BF16Kernel::with_rounded_input(bytes)
    }
}

fn weights<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    width: usize,
    rows: usize,
    experts: Option<usize>,
    arch: &str,
) -> Result<Vec<Weight<'a>>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    let mut shape = vec![width as u64, rows as u64];
    if let Some(count) = experts {
        shape.push(count as u64);
    }
    let data = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing data for {name}"))?;
    let ty = info.ggml_type;
    let valid = info.dims == shape
        && info.checked_nbytes() == Some(data.len() as u64)
        && matches!(
            ty,
            GGMLType::F32
                | GGMLType::F16
                | GGMLType::BF16
                | GGMLType::Q8_0
                | GGMLType::IQ4_NL
                | GGMLType::Q4K
                | GGMLType::NVFP4
        )
        && (ty != GGMLType::Q4K || width.is_multiple_of(256));
    if !valid {
        return Err(format!("Invalid Inkling 2 tensor {name}: {:?} {ty:?}, expected {shape:?} and supported row storage", info.dims));
    }
    Ok(data
        .chunks_exact(data.len() / experts.unwrap_or(1))
        .map(|bytes| {
            if ty == GGMLType::F32 {
                Weight::from_f32_bytes(bytes, width, rows).expect("shape and size checked")
            } else if ty == GGMLType::BF16 {
                Weight {
                    kernel: Box::new(bf16_kernel(arch, bytes)),
                    ggml_type: ty,
                    n_in: width,
                    n_out: rows,
                }
            } else if ty == GGMLType::NVFP4 {
                Weight {
                    kernel: Box::new(crate::ops::kernel::nvfp4::Nvfp4(bytes)),
                    ggml_type: ty,
                    n_in: width,
                    n_out: rows,
                }
            } else {
                Weight::from_quantized(QuantizedTensor::from_bytes(bytes, ty, width, rows))
            }
        })
        .collect())
}

impl<'a> Model<'a> {
    pub(crate) fn load(
        source: &'a dyn TensorSource,
        pool: Arc<ComputePool>,
        tokenizer_vocab: usize,
    ) -> Result<Self, String> {
        let arch = match source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
        {
            Some(ARCH) => ARCH,
            Some(LEGACY_ARCH) => LEGACY_ARCH,
            _ => return Err("Expected a looped Inkling 2 GGUF".into()),
        };
        let legacy = arch == LEGACY_ARCH;
        let dim = |key| dimension(metadata(source, arch, key)?, key);
        let float = |key: &str, default: Option<f32>, zero: bool| {
            let name = format!("{arch}.{key}");
            let value = match source.metadata(&name) {
                Some(value) => value.to_f64().map(|v| v as f32),
                None => default,
            };
            value
                .filter(|v| v.is_finite() && (*v > 0.0 || zero && *v == 0.0))
                .ok_or_else(|| format!("Invalid {name}"))
        };
        let declared = dim("block_count")?;
        let start = dim(if legacy {
            "loop.core_start"
        } else {
            "loop.start"
        })?;
        let end = dim(if legacy { "loop.core_end" } else { "loop.end" })?;
        let passes = dim(if legacy { "num_loops" } else { "loop.count" })?;
        if declared > 512 || start >= end || end > declared || !(2..=64).contains(&passes) {
            return Err("Invalid Inkling 2 loop dimensions".into());
        }
        let repeated = (end - start) * (passes - 1);
        let physical = if legacy {
            declared
                .checked_sub(repeated)
                .ok_or("Invalid Inkling 2 legacy layer count")?
        } else {
            declared
        };
        let rank = dim("loop.gate_rank")?;
        let block = dim("attn_res.block_size")?;
        if !matches!(
            source.metadata("inkling2_loop.loop.varying"),
            None | Some(MetaValue::Bool(false))
        ) || end > physical
            || !start.is_multiple_of(block)
            || !end.is_multiple_of(block)
            || physical + repeated > 512
        {
            return Err("Invalid or variable Inkling 2 loop".into());
        }
        let cfg = Config {
            width: dim("embedding_length")?,
            vocab: dim("vocab_size_unpadded")?,
            context: dim("context_length")?,
            head_dim: dim("attention.key_length")?,
            relative: dim("attention.relative_length")?,
            extent: dim("attention.relative_extent")?,
            window: dim("attention.sliding_window")?,
            taps: dim("shortconv.l_cache")?,
            routes: dim("expert_used_count")?,
            experts: dim("expert_count")?,
            inner: dim("expert_feed_forward_length")?,
            start,
            end,
            passes,
            block,
            eps: float("attention.layer_norm_rms_epsilon", None, false)?,
            qk_clip: float("attention.qk_clip", None, false)?,
            rel_clip: float("attention.relative_clip", None, false)?,
            log_floor: dim("attention.log_scale_floor")?,
            log_alpha: float("attention.log_scale_alpha", None, true)?,
            beta: float("activation.situ_beta", None, false)?,
            up_beta: float("activation.situ_linear_beta", None, false)?,
            route_scale: float("expert_weights_scale", Some(1.0), false)?,
            softcap: float("final_logit_softcapping", Some(0.0), true)?,
        };
        let padded = dim("vocab_size")?;
        if cfg.vocab != tokenizer_vocab
            || cfg.vocab > padded
            || cfg.routes > cfg.experts
            || cfg.experts > 4096
            || !(2..=64).contains(&cfg.taps)
            || [
                "attention.value_length",
                "attention.key_length_swa",
                "attention.value_length_swa",
            ]
            .iter()
            .any(|key| dim(key) != Ok(cfg.head_dim))
        {
            return Err("Invalid Inkling 2 vocabulary, convolution or attention dimensions".into());
        }
        let pattern = metadata(source, arch, "attention.sliding_window_pattern")?
            .to_arr()
            .filter(|arr| arr.len() == declared)
            .ok_or("Invalid Inkling 2 sliding-window pattern")?;
        let heads = dimensions(source, arch, "attention.head_count", declared)?;
        let kv_heads = dimensions(source, arch, "attention.head_count_kv", declared)?;
        if legacy {
            for visit in end..end + repeated {
                let physical = start + (visit - start) % (end - start);
                if heads[visit] != heads[physical]
                    || kv_heads[visit] != kv_heads[physical]
                    || !matches!((&pattern[visit], &pattern[physical]), (MetaValue::Bool(a), MetaValue::Bool(b)) if a == b)
                {
                    return Err(format!(
                        "Inkling 2 legacy visit {visit} differs from layer {physical}"
                    ));
                }
            }
        }
        let w = cfg.width;
        let linear = |name: &str, i, o| -> Result<Weight<'a>, String> {
            Ok(weights(source, name, i, o, None, arch)?.remove(0))
        };
        let small = |name: &str, dims: &[usize]| {
            load_f32_tensor(
                source,
                name,
                &dims.iter().map(|&d| d as u64).collect::<Vec<_>>(),
            )
        };
        let legacy_queries = if legacy {
            let shape = [w, 2 * (end - start)];
            Some((
                small("loop_res_query.weight", &shape)?,
                small("loop_kv_res_query.weight", &shape)?,
            ))
        } else {
            None
        };
        let mut layers = Vec::with_capacity(physical);
        for i in 0..physical {
            let visit = if legacy && i >= end { i + repeated } else { i };
            let sliding = match &pattern[visit] {
                MetaValue::Bool(v) => *v,
                _ => return Err("Inkling 2 sliding-window pattern requires boolean entries".into()),
            };
            let h = heads[visit];
            let kv = kv_heads[visit];
            if !h.is_multiple_of(kv) {
                return Err(format!("Invalid head layout at layer {i}"));
            }
            let q = h.checked_mul(cfg.head_dim).ok_or("Q width overflow")?;
            let k = kv.checked_mul(cfg.head_dim).ok_or("KV width overflow")?;
            let r = h
                .checked_mul(cfg.relative)
                .ok_or("Relative width overflow")?;
            let prefix = |field: &str| format!("blk.{i}.{field}");
            let l = |field: &str, a, b| linear(&prefix(field), a, b);
            let f = |field: &str, dims: &[usize]| small(&prefix(field), dims);
            let input = if sliding {
                AttentionInput::Sliding(f("attn_norm.weight", &[w])?)
            } else {
                let dynamic = kv
                    .checked_mul(cfg.taps)
                    .ok_or("Convolution width overflow")?;
                AttentionInput::Full {
                    norms: [
                        f("attn_q_inp_norm.weight", &[w])?,
                        f("attn_k_inp_norm.weight", &[w])?,
                        f("attn_v_inp_norm.weight", &[w])?,
                    ],
                    k_dynamic: l("attn_k_conv_proj.weight", w, dynamic)?,
                    v_dynamic: l("attn_v_conv_proj.weight", w, dynamic)?,
                }
            };
            let repeat = if (start..end).contains(&i) {
                let names = if legacy {
                    ["loop_attn", "loop_k", "loop_v", "loop_mlp"]
                } else {
                    ["loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"]
                };
                let controls = names
                    .iter()
                    .map(|kind| {
                        Ok(Control {
                            down: l(&format!("{kind}_down.weight"), w * 2, rank)?,
                            gain: l(&format!("{kind}_gain.weight"), rank, w)?,
                            forget: l(&format!("{kind}_forget.weight"), rank, w)?,
                        })
                    })
                    .collect::<Result<_, String>>()?;
                let queries = if let Some((q, kv)) = &legacy_queries {
                    let first = 2 * (i - start) * w;
                    let median = first + w;
                    let last = median + w;
                    [
                        &q[first..median],
                        &kv[first..median],
                        &kv[median..last],
                        &q[median..last],
                    ]
                    .concat()
                } else {
                    f("loop_msg_query.weight", &[w, 4])?
                };
                Some(Loop { queries, controls })
            } else {
                None
            };
            let attn_query = if i == 0 {
                Vec::new()
            } else if sliding {
                // Published files use both rank-one and [width, 1] tensors.
                let name = "attn_res_query.weight";
                if source
                    .tensor_info(&prefix(name))
                    .is_some_and(|info| info.dims == [w as u64, 1])
                {
                    f(name, &[w, 1])?
                } else {
                    f(name, &[w])?
                }
            } else {
                f("attn_res_query.weight", &[w, 3])?
            };
            let expert_scale = |field: &str| {
                if source.tensor_info(&prefix(field)).is_some() {
                    f(field, &[cfg.experts])
                } else {
                    Ok(vec![1.0; cfg.experts])
                }
            };
            layers.push(Layer {
                heads: h,
                kv_heads: kv,
                input,
                repeat,
                attn_query,
                q: l("attn_q.weight", w, q)?,
                k: l("attn_k.weight", w, k)?,
                v: l("attn_v.weight", w, k)?,
                o: l("attn_output.weight", q, w)?,
                gate: l("attn_gate.weight", w, q)?,
                relative: l("attn_rel.weight", w, r)?,
                bias: f(
                    "attn_rel_bias.weight",
                    &[cfg.relative, if sliding { cfg.window } else { cfg.extent }],
                )?,
                sink: l("attn_sink_proj.weight", w, h)?,
                q_scale: f("attn_q_clip.weight", &[cfg.head_dim, h])?,
                r_scale: f("attn_rel_clip.weight", &[cfg.relative, h])?,
                k_conv: f("attn_k_conv.weight", &[cfg.taps, k])?,
                v_conv: f("attn_v_conv.weight", &[cfg.taps, k])?,
                attn_conv: f("attn_post_conv.weight", &[cfg.taps, w])?,
                ffn_conv: f("ffn_post_conv.weight", &[cfg.taps, w])?,
                ffn_query: f("ffn_res_query.weight", &[w])?,
                gate_up_scale: expert_scale("ffn_gate_up_exps.scale")?,
                down_scale: expert_scale("ffn_down_exps.scale")?,
                ffn_norm: f("ffn_norm.weight", &[w])?,
                router: l("ffn_gate_inp.weight", w, cfg.experts)?,
                route_bias: if source.tensor_info(&prefix("exp_probs_b.bias")).is_some() {
                    f("exp_probs_b.bias", &[cfg.experts])?
                } else {
                    vec![0.0; cfg.experts]
                },
                gate_up: weights(
                    source,
                    &prefix("ffn_gate_up_exps.weight"),
                    w,
                    cfg.inner * 2,
                    Some(cfg.experts),
                    arch,
                )?,
                down: weights(
                    source,
                    &prefix("ffn_down_exps.weight"),
                    cfg.inner,
                    w,
                    Some(cfg.experts),
                    arch,
                )?,
            });
        }
        Ok(Self {
            arch,
            cfg,
            layers,
            pool,
            embedding: linear("token_embd.weight", w, padded)?,
            embedding_norm: small("token_embd_norm.weight", &[w])?,
            output: linear("output.weight", w, padded)?,
            output_query: small("output_res_query.weight", &[w])?,
            output_norm: small("output_norm.weight", &[w])?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{bf16_kernel, ARCH, LEGACY_ARCH};

    /// The wide BF16 accumulation is opt-in per architecture: the loop
    /// runtime needs it, the legacy runtime keeps the pinned F32 contract.
    #[test]
    fn wide_bf16_accumulation_is_opt_in_per_architecture() {
        assert!(bf16_kernel(ARCH, &[]).wide_accumulation());
        assert!(!bf16_kernel(LEGACY_ARCH, &[]).wide_accumulation());
    }
}
