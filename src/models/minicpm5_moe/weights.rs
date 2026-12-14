use super::config::Config;
use crate::core::tensor::{load_f32_tensor, load_weight_any, GGMLType, TensorSource};
use crate::ops::kernel::bf16::BF16Kernel;
use crate::ops::kernel::f16::F16Kernel;
use crate::ops::kernel::{QuantizedTensor, Weight};
use std::sync::Arc;

pub(super) struct Mlp<'w> {
    pub gate: Weight<'w>,
    pub up: Weight<'w>,
    pub down: Weight<'w>,
}

pub(super) struct Experts<'w> {
    pub router: Weight<'w>,
    pub bias: Vec<f32>,
    pub routed: Vec<Mlp<'w>>,
    #[cfg(feature = "vulkan")]
    pub routed_storage: [&'w [u8]; 3],
    pub shared: Option<Mlp<'w>>,
}

pub(super) enum Ffn<'w> {
    Dense(Mlp<'w>),
    Moe(Experts<'w>),
}

pub(super) struct Layer<'w> {
    pub attn_norm: Vec<f32>,
    pub q: Weight<'w>,
    pub k: Weight<'w>,
    pub v: Weight<'w>,
    pub attn_gate: Weight<'w>,
    pub attn_out: Weight<'w>,
    pub ffn_norm: Vec<f32>,
    pub ffn: Ffn<'w>,
}

pub(super) struct Weights<'w> {
    pub embedding: Weight<'w>,
    pub output: Option<Weight<'w>>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Layer<'w>>,
}

pub(super) struct Model {
    pub config: Config,
    pub weights: Weights<'static>,
    #[cfg(feature = "vulkan")]
    pub device_weights: std::sync::Mutex<Option<Arc<super::device::DeviceWeights>>>,
    #[cfg(feature = "vulkan")]
    pub expert_weights: std::sync::Mutex<Option<Arc<super::expert::ExpertDeviceWeights>>>,
    _source: Arc<dyn TensorSource>,
}

impl Model {
    #[cfg(feature = "vulkan")]
    pub(super) fn mapped_file(&self) -> Option<Arc<memmap2::Mmap>> {
        self._source.mapped_file()
    }

    pub fn load(source: Arc<dyn TensorSource>, vocab: usize) -> Result<Self, String> {
        let config = Config::load(source.as_ref())?;
        let weights = Weights::load(source.as_ref(), &config, vocab)?;
        // SAFETY: Weights borrow immutable data from the retained Arc. The
        // source field drops after the weights, which are only borrowed from
        // this Model for inference.
        let weights = unsafe { std::mem::transmute::<Weights<'_>, Weights<'static>>(weights) };
        Ok(Self {
            config,
            weights,
            #[cfg(feature = "vulkan")]
            device_weights: std::sync::Mutex::new(None),
            #[cfg(feature = "vulkan")]
            expert_weights: std::sync::Mutex::new(None),
            _source: source,
        })
    }
}

impl<'w> Weights<'w> {
    fn load(source: &'w dyn TensorSource, cfg: &Config, vocab: usize) -> Result<Self, String> {
        let h = cfg.hidden;
        let q = cfg.query_width();
        let kv = cfg.kv_width();
        let embedding = matrix(source, "token_embd.weight", h, vocab)?;
        if !embedding.supports_embedding_lookup() {
            return Err(format!(
                "unsupported MiniCPM5 embedding storage {:?}",
                embedding.ggml_type
            ));
        }
        let output = source
            .tensor_info("output.weight")
            .map(|_| matrix(source, "output.weight", h, vocab))
            .transpose()?;
        let output_norm = load_f32_tensor(source, "output_norm.weight", &[h as u64])?;

        let mut layers = Vec::new();
        for index in 0..cfg.layers {
            let prefix = format!("blk.{index}");
            // The published converter emits separate, unbiased Q/K/V. Reject
            // alternative layouts before loading the corresponding projections.
            for suffix in [
                "attn_qkv.weight",
                "attn_q.bias",
                "attn_k.bias",
                "attn_v.bias",
            ] {
                let name = format!("{prefix}.{suffix}");
                if source.tensor_info(&name).is_some() {
                    return Err(format!("{name}: unsupported MiniCPM5 attention layout"));
                }
            }
            let projection = |name: &str, input, output| {
                matrix(source, &format!("{prefix}.{name}.weight"), input, output)
            };
            let vector = |name: &str| {
                load_f32_tensor(source, &format!("{prefix}.{name}.weight"), &[h as u64])
            };
            let mlp = |suffix: &str, width| -> Result<Mlp<'w>, String> {
                Ok(Mlp {
                    gate: projection(&format!("ffn_gate{suffix}"), h, width)?,
                    up: projection(&format!("ffn_up{suffix}"), h, width)?,
                    down: projection(&format!("ffn_down{suffix}"), width, h)?,
                })
            };
            let ffn = if index < cfg.dense_layers {
                Ffn::Dense(mlp("", cfg.dense_width)?)
            } else {
                let experts = |name: &str, input, output| {
                    grouped_matrix(
                        source,
                        &format!("{prefix}.ffn_{name}_exps.weight"),
                        input,
                        output,
                        cfg.experts,
                    )
                };
                let gate = experts("gate", h, cfg.expert_width)?;
                let up = experts("up", h, cfg.expert_width)?;
                let down = experts("down", cfg.expert_width, h)?;
                #[cfg(feature = "vulkan")]
                let routed_storage = [gate.storage, up.storage, down.storage];
                let routed = gate
                    .matrices
                    .into_iter()
                    .zip(up.matrices)
                    .zip(down.matrices)
                    .map(|((gate, up), down)| Mlp { gate, up, down })
                    .collect();
                Ffn::Moe(Experts {
                    router: projection("ffn_gate_inp", h, cfg.experts)?,
                    bias: load_f32_tensor(
                        source,
                        &format!("{prefix}.exp_probs_b.bias"),
                        &[cfg.experts as u64],
                    )?,
                    routed,
                    #[cfg(feature = "vulkan")]
                    routed_storage,
                    shared: (cfg.shared_width > 0)
                        .then(|| mlp("_shexp", cfg.shared_width))
                        .transpose()?,
                })
            };
            layers.push(Layer {
                attn_norm: vector("attn_norm")?,
                q: projection("attn_q", h, q)?,
                k: projection("attn_k", h, kv)?,
                v: projection("attn_v", h, kv)?,
                attn_gate: projection("attn_gate", h, q)?,
                attn_out: projection("attn_output", q, h)?,
                ffn_norm: vector("ffn_norm")?,
                ffn,
            });
        }
        Ok(Self {
            embedding,
            output,
            output_norm,
            layers,
        })
    }

    pub fn head(&self) -> &Weight<'w> {
        self.output.as_ref().unwrap_or(&self.embedding)
    }
}

pub(super) fn matrix<'w>(
    source: &'w dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
) -> Result<Weight<'w>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    if info.dims != [input as u64, output as u64] {
        return Err(format!(
            "{name}: shape {:?}, expected [{input}, {output}]",
            info.dims
        ));
    }
    // I2_S can be represented by QuantizedTensor, but its matmul is only
    // implemented by the BitNet trunk, not the shared projection kernels.
    if info.ggml_type == GGMLType::I2_S {
        return Err(format!("{name}: unsupported weight storage I2_S"));
    }
    if matches!(info.ggml_type, GGMLType::BF16 | GGMLType::F16) {
        let bytes = source
            .tensor_slice(name)
            .ok_or_else(|| format!("missing tensor data {name}"))?;
        if info.checked_nbytes() != Some(bytes.len() as u64) {
            return Err(format!(
                "{name}: invalid {:?} matrix byte length",
                info.ggml_type
            ));
        }
        return Ok(float16_matrix(bytes, info.ggml_type, input, output));
    }
    load_weight_any(source, name, input, output, None)
}

struct GroupedMatrix<'w> {
    matrices: Vec<Weight<'w>>,
    #[cfg(feature = "vulkan")]
    storage: &'w [u8],
}

fn grouped_matrix<'w>(
    source: &'w dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
    count: usize,
) -> Result<GroupedMatrix<'w>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    if info.dims != [input as u64, output as u64, count as u64] {
        return Err(format!(
            "{name}: shape {:?}, expected [{input}, {output}, {count}]",
            info.dims
        ));
    }
    if info.ggml_type == GGMLType::I2_S || !QuantizedTensor::supports(info.ggml_type) {
        return Err(format!(
            "{name}: unsupported weight storage {:?}",
            info.ggml_type
        ));
    }
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("missing tensor data {name}"))?;
    if info.checked_nbytes() != Some(bytes.len() as u64) || bytes.is_empty() {
        return Err(format!(
            "{name}: invalid grouped expert byte length or block alignment"
        ));
    }
    // GGUF stores one complete [input, output] matrix per expert.
    let matrices = bytes
        .chunks_exact(bytes.len() / count)
        .map(|matrix| {
            if info.ggml_type == GGMLType::F32 {
                return Weight::from_f32_bytes(matrix, input, output)
                    .ok_or_else(|| format!("{name}: unaligned F32 expert"));
            }
            if matches!(info.ggml_type, GGMLType::BF16 | GGMLType::F16) {
                return Ok(float16_matrix(matrix, info.ggml_type, input, output));
            }
            let mut weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                matrix,
                info.ggml_type,
                input,
                output,
            ));
            weight.n_in = input;
            weight.n_out = output;
            Ok(weight)
        })
        .collect::<Result<_, _>>()?;
    Ok(GroupedMatrix {
        matrices,
        #[cfg(feature = "vulkan")]
        storage: bytes,
    })
}

fn float16_matrix(bytes: &[u8], ty: GGMLType, input: usize, output: usize) -> Weight<'_> {
    // The reference rounds activation rows for BF16 weights and retains
    // F32 rows for F16 weights. Both kernels use native SIMD accumulation.
    Weight {
        kernel: match ty {
            GGMLType::BF16 => Box::new(BF16Kernel::with_rounded_input(bytes)),
            GGMLType::F16 => Box::new(F16Kernel::with_f32_input(bytes)),
            _ => unreachable!("float16 matrix called with {ty:?}"),
        },
        ggml_type: ty,
        n_in: input,
        n_out: output,
    }
}
