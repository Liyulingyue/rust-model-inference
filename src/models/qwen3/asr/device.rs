//! The Qwen3-ASR audio tower's Vulkan path.
//!
//! The tower is two parts: the convolution stack (three stride-two
//! convolutions over the log-Mel) and the **Transformer** that follows it
//! (a pre-norm encoder with a bidirectional attention and a GELU feed
//! forward).  This module owns the second part, because it is the expensive
//! one -- it is 90% of the tower's time -- and because it is the part that
//! maps onto the shared device operators: a projection, a LayerNorm, an
//! attention, a GELU and a residual add.
//!
//! The convolution stack stays on the host: it is three small convolutions
//! over a 128-mel input, and its output is a single row of 7 680 values per
//! token.  Moving it would mean a round trip per stage for a part that
//! costs 0.5 s of the tower's 4.4 s.
//!
//! The weights go to the device **as they are**: the GGUF stores a
//! projection row-major `[n_out][n_in]`, and that is the layout the shared
//! matmul kernels read, so nothing has to be repacked on the host.

use crate::models::qwen3::asr::mel_encoder::{AudioLinear, AudioTransformerLayer};
use crate::ops::audio::transformer::LayerNormWeights;
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::ops::{
    ArenaLayout, ArenaRegion, GpuMatmulSpec, KvPlacement, OperatorBindings, Qwen3Ops, TokenCommands,
};
use crate::vulkan::{VulkanContext, VulkanError};

const LAYER_NORM_SHADER: &[u8] = include_bytes!("../../../../shaders/bin/layer_norm.spv");
const LAYER_NORM_EXACT_SHADER: &[u8] =
    include_bytes!("../../../../shaders/bin/layer_norm_exact.spv");
const ADD_BIAS_SHADER: &[u8] = include_bytes!("../../../../shaders/bin/add_bias.spv");
const BIAS_GELU_SHADER: &[u8] = include_bytes!("../../../../shaders/bin/bias_gelu.spv");
const BIAS_GELU_EXACT_SHADER: &[u8] = include_bytes!("../../../../shaders/bin/bias_gelu_exact.spv");
const ATTENTION_EXACT_SHADER: &[u8] = include_bytes!("../../../../shaders/bin/attention_exact.spv");

/// The widest token count the exact attention's workgroup memory holds.
///
/// The shader keeps one row of scores in the workgroup's memory, and the
/// audio tower's widest window holds 104 tokens.
const ATTENTION_EXACT_MAX_TOKENS: usize = 128;

/// One projection on the device.
struct Projection {
    bindings: OperatorBindings,
    n_in: usize,
    n_out: usize,
}

impl Projection {
    fn upload(
        ops: &mut Qwen3Ops<'static>,
        buffers: &mut UploadedBuffers,
        linear: &AudioLinear,
    ) -> Result<Self, VulkanError> {
        let spec = GpuMatmulSpec::prepared(&linear.weight)?;
        let bytes = linear.weight.kernel.weight_bytes().ok_or_else(|| {
            VulkanError::UnsupportedShape("missing audio projection weights".into())
        })?;
        let buffer = buffers.upload(bytes)?;
        let bindings = ops.bind_weight_buffers_mode(&[buffer], &[spec.format], spec.mode)?;
        Ok(Self {
            bindings,
            n_in: linear.input,
            n_out: linear.output,
        })
    }

    /// Project `rows` rows of `input` into `output`.
    ///
    /// The output's row stride is given in floats: a projection whose output
    /// is narrower than its destination region writes into the region's
    /// leading columns.
    fn record(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        layout: &ArenaLayout,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        output_stride: usize,
    ) -> Result<(), VulkanError> {
        ops.record_weight_matmul_rows(
            commands,
            self.bindings,
            input,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_input_sums,
            layout.q8k,
            layout.q8k_scales,
            &[(output, self.n_out, output_stride * 4)],
            self.n_in,
            rows,
            self.n_in,
        )
    }
}

/// The affine part of a LayerNorm, in the arena.
#[derive(Clone, Copy)]
struct Norm {
    weight: ArenaRegion,
    bias: ArenaRegion,
    eps: f32,
}

/// The constants of one Transformer layer.
#[derive(Clone, Copy)]
struct LayerConstants {
    norm1: Norm,
    norm2: Norm,
    q_bias: ArenaRegion,
    k_bias: ArenaRegion,
    v_bias: ArenaRegion,
    output_bias: ArenaRegion,
    up_bias: ArenaRegion,
    down_bias: ArenaRegion,
}

/// One Transformer layer on the device.
struct DeviceLayer {
    constants: LayerConstants,
    q: Projection,
    k: Projection,
    v: Projection,
    output: Projection,
    up: Projection,
    down: Projection,
}

/// The audio tower's Transformer on the device.
pub(crate) struct AudioDevice {
    ops: Qwen3Ops<'static>,
    _weights: UploadedBuffers,
    layer_norm: usize,
    add_bias: usize,
    gelu: usize,
    /// The exact attention, when the device has `shaderFloat64`.
    attention: Option<usize>,
    layout: ArenaLayout,
    /// The projector's intermediate: `projection` wide, one row per token.
    projector_mid: ArenaRegion,
    layers: Vec<DeviceLayer>,
    post_ln: Norm,
    projector_1: Projection,
    projector_2: Projection,
    projector_1_bias: ArenaRegion,
    projector_2_bias: ArenaRegion,
    max_tokens: usize,
    hidden: usize,
    ffn: usize,
    /// The width of the projector's intermediate.
    projector_width: usize,
    heads: usize,
    head_dim: usize,
    projection: usize,
}

/// The constants of the arena: the LayerNorms' weights and biases and the
/// projections' biases.
///
/// They live in the arena rather than in their own buffers, because the
/// operators that read them read the arena by word offset -- and a
/// descriptor set per constant would cost more than the constants.
struct Constants {
    offset: usize,
    values: Vec<f32>,
}

impl Constants {
    fn new(offset: usize) -> Self {
        Self {
            offset,
            values: Vec::new(),
        }
    }

    fn push(&mut self, values: &[f32]) -> ArenaRegion {
        self.values.extend_from_slice(values);
        let region = ArenaRegion {
            offset: self.offset,
            size: values.len() * 4,
        };
        self.offset += region.size;
        region
    }

    fn norm(&mut self, weights: &LayerNormWeights, eps: f32) -> Norm {
        Norm {
            weight: self.push(&weights.weight),
            bias: self.push(&weights.bias),
            eps,
        }
    }
}

impl AudioDevice {
    /// Build the device session, or say why the device cannot host the tower.
    pub(crate) fn new(
        context: &'static VulkanContext,
        hidden: usize,
        ffn: usize,
        heads: usize,
        projection: usize,
        epsilon: f32,
        max_tokens: usize,
        layers: &[AudioTransformerLayer],
        post_ln: &LayerNormWeights,
        projector_1: &AudioLinear,
        projector_2: &AudioLinear,
        exact: bool,
    ) -> Result<Self, VulkanError> {
        let head_dim = hidden
            .checked_div(heads)
            .filter(|head_dim| *head_dim > 0 && head_dim * heads == hidden)
            .ok_or_else(|| {
                VulkanError::UnsupportedShape("invalid audio attention head shape".into())
            })?;
        if max_tokens == 0 || layers.is_empty() {
            return Err(VulkanError::UnsupportedShape(
                "the audio tower has no layers to run".into(),
            ));
        }
        // The device's projections reproduce the host's for the formats the
        // audio tower ships.  The float ones agree to a rounding error, and
        // Q8_0 agrees **bit for bit**: its activations quantize to the same
        // int8 bytes on both sides, and the products of int8 bytes sum
        // exactly, so the order of the reduction cannot show.  A format
        // that is not on the list has no device contract.
        //
        // The Q8_0 contract needs the **exact** path, though: it is the
        // attention's softmax that decides those int8 bytes, and without
        // the exact attention the device's softmax is online while the
        // host's is materialized.  The two differ by 2e-7 to 5e-7 relative,
        // which is enough to flip a byte and to move the tower's embeddings
        // by 3.7% -- a different model's.  The exact path needs
        // `shaderFloat64`, so a device without it keeps the Q8_0 tower on
        // the host.
        let unsupported = layers
            .iter()
            .flat_map(|layer| {
                [
                    &layer.q,
                    &layer.k,
                    &layer.v,
                    &layer.output,
                    &layer.up,
                    &layer.down,
                ]
            })
            .chain([projector_1, projector_2])
            .find(|linear| !has_device_contract(linear.weight.ggml_type, exact));
        if unsupported.is_some() {
            return Err(VulkanError::UnsupportedShape(
                "the audio tower's weights have no device contract: the \
                 Q8_0 activations need the exact attention, and it needs \
                 shaderFloat64"
                    .into(),
            ));
        }
        // The arena holds the activations of the widest window, the
        // attention's scratch and the constants.
        let layout = ArenaLayout::build_rows_with_attention(
            hidden,
            ffn,
            heads,
            heads,
            head_dim,
            max_tokens * projection,
            layers.len(),
            1,
            max_tokens,
            0,
            true,
            KvPlacement::External { keep_delta: false },
            false,
        )?;
        let mut cursor = layout.total_size();
        // The projector's intermediate is as wide as the **first** projection
        // (the LayerNorm's width), and the second one reads it back at that
        // width: the two have to agree, or the intermediate is read at the
        // wrong offset.
        let projector_width = projector_1.output;
        let projector_mid = ArenaRegion {
            offset: cursor,
            size: max_tokens * projector_width * 4,
        };
        cursor += projector_mid.size;
        let mut constants = Constants::new(cursor);

        let mut layer_constants = Vec::with_capacity(layers.len());
        for layer in layers {
            layer_constants.push(LayerConstants {
                norm1: constants.norm(&layer.ln1, epsilon),
                norm2: constants.norm(&layer.ln2, epsilon),
                q_bias: constants.push(&layer.q.bias),
                k_bias: constants.push(&layer.k.bias),
                v_bias: constants.push(&layer.v.bias),
                output_bias: constants.push(&layer.output.bias),
                up_bias: constants.push(&layer.up.bias),
                down_bias: constants.push(&layer.down.bias),
            });
        }
        let post_ln = constants.norm(post_ln, epsilon);
        let projector_1_bias = constants.push(&projector_1.bias);
        let projector_2_bias = constants.push(&projector_2.bias);
        let constants_start = constants.offset - constants.values.len() * 4;
        let arena_size = constants.offset;

        // Every projection needs its own descriptor set.
        let descriptor_capacity = layers
            .len()
            .checked_mul(6)
            .and_then(|count| count.checked_add(4))
            .ok_or(VulkanError::OutOfMemory)?;
        let mut ops =
            Qwen3Ops::new_device_local_with_size(context, arena_size, descriptor_capacity)?;
        ops.write_f32(
            ArenaRegion {
                offset: constants_start,
                size: arena_size - constants_start,
            },
            &constants.values,
        )?;
        drop(constants);

        // The exact LayerNorm reproduces the host's arithmetic: the f64
        // reduction, the single rounding to f32 and the `1.0 / sqrt`
        // inverse. It and the exact GELU need `shaderFloat64`; a device
        // without it keeps the fast ones, which agree with the host to
        // about 1e-6 -- enough for the float weights, not for Q8_0.
        let layer_norm = if exact {
            ops.add_shader(LAYER_NORM_EXACT_SHADER)?
        } else {
            ops.add_shader(LAYER_NORM_SHADER)?
        };
        let add_bias = ops.add_shader(ADD_BIAS_SHADER)?;
        // The exact GELU transcribes the host's `gelu_erf_exact` (a
        // Chebyshev polynomial for erf, f64, no fused multiply-add): the
        // device's `bias_gelu.comp` is an A-S 7.1.26 approximation of the
        // host's libc `erff`, and that difference is enough to flip an
        // int8 byte in the Q8_0 path.
        let gelu = if exact {
            ops.add_shader(BIAS_GELU_EXACT_SHADER)?
        } else {
            ops.add_shader(BIAS_GELU_SHADER)?
        };
        // The exact attention is the host's materialized attention, in the
        // host's arithmetic: the scores' dot, the softmax and the values'
        // dot all run in the one reduction order the host uses, and the
        // exponential is the portable one.  It needs `shaderFloat64`, like
        // the exact LayerNorm and the exact GELU.
        let attention = if exact {
            Some(ops.add_shader(ATTENTION_EXACT_SHADER)?)
        } else {
            None
        };

        let mut buffers = UploadedBuffers::new(context);
        let mut device_layers = Vec::with_capacity(layers.len());
        for (layer, layer_constants) in layers.iter().zip(&layer_constants) {
            device_layers.push(DeviceLayer {
                constants: *layer_constants,
                q: Projection::upload(&mut ops, &mut buffers, &layer.q)?,
                k: Projection::upload(&mut ops, &mut buffers, &layer.k)?,
                v: Projection::upload(&mut ops, &mut buffers, &layer.v)?,
                output: Projection::upload(&mut ops, &mut buffers, &layer.output)?,
                up: Projection::upload(&mut ops, &mut buffers, &layer.up)?,
                down: Projection::upload(&mut ops, &mut buffers, &layer.down)?,
            });
        }
        let projector_1 = Projection::upload(&mut ops, &mut buffers, projector_1)?;
        let projector_2 = Projection::upload(&mut ops, &mut buffers, projector_2)?;
        Ok(Self {
            ops,
            _weights: buffers,
            layer_norm,
            add_bias,
            gelu,
            attention,
            layout,
            projector_mid,
            layers: device_layers,
            post_ln,
            projector_1,
            projector_2,
            projector_1_bias,
            projector_2_bias,
            max_tokens,
            hidden,
            ffn,
            projector_width,
            heads,
            head_dim,
            projection,
        })
    }

    /// Run the Transformer and the projector over one window.
    ///
    /// `hidden` holds the positioned convolution output: one row of
    /// `hidden` values per token.  The result is the projected audio
    /// embedding, one row of `projection` values per token.
    pub(crate) fn encode(&mut self, hidden: &[f32], tokens: usize) -> Result<Vec<f32>, String> {
        if tokens == 0 || tokens > self.max_tokens {
            return Err(format!(
                "the audio tower's device session holds {} tokens, not {tokens}",
                self.max_tokens
            ));
        }
        let expected = tokens
            .checked_mul(self.hidden)
            .ok_or_else(|| "the audio tower's token count overflows".to_string())?;
        if hidden.len() != expected {
            return Err(format!(
                "the audio tower's device session got {} values for {tokens} tokens",
                hidden.len()
            ));
        }
        self.ops
            .write_f32(self.layout.x, hidden)
            .map_err(|error| format!("the audio tower's device upload failed: {error}"))?;
        let mut commands = TokenCommands::begin(self.ops.context())
            .map_err(|error| format!("the audio tower's device session failed: {error}"))?;
        for layer in &self.layers {
            self.record_layer(&mut commands, layer, tokens)?;
        }
        self.record_projector(&mut commands, tokens)?;
        commands
            .submit_and_wait()
            .map_err(|error| format!("the audio tower's device run failed: {error}"))?;
        let values = tokens
            .checked_mul(self.projection)
            .ok_or_else(|| "the audio tower's output overflows".to_string())?;
        let mut read = vec![0.0f32; values];
        self.ops
            .read_f32_into(self.layout.logits, &mut read)
            .map_err(|error| format!("the audio tower's device read failed: {error}"))?;
        Ok(read)
    }

    fn record_layer(
        &self,
        commands: &mut TokenCommands<'_>,
        layer: &DeviceLayer,
        tokens: usize,
    ) -> Result<(), String> {
        let width = self.hidden;
        self.record_norm(
            commands,
            self.layout.x,
            self.layout.normed,
            &layer.constants.norm1,
            tokens,
        )?;
        for (projection, region) in [
            (&layer.q, self.layout.q),
            (&layer.k, self.layout.k),
            (&layer.v, self.layout.v),
        ] {
            projection.record(
                &self.ops,
                commands,
                &self.layout,
                self.layout.normed,
                region,
                tokens,
                width,
            )?;
        }
        for (region, bias) in [
            (self.layout.q, layer.constants.q_bias),
            (self.layout.k, layer.constants.k_bias),
            (self.layout.v, layer.constants.v_bias),
        ] {
            self.record_bias(commands, region, bias, tokens)?;
        }
        let spec = crate::ops::nn::AttentionSpec {
            query_tokens: tokens,
            key_tokens: tokens,
            query_heads: self.heads,
            key_value_heads: self.heads,
            head_dim: self.head_dim,
            causal: false,
            scale: 1.0 / (self.head_dim as f32).sqrt(),
        };
        match self.attention {
            Some(shader) => self.record_exact_attention(commands, shader, tokens, spec.scale)?,
            None => self
                .ops
                .record_online_attention(
                    commands,
                    self.layout.q,
                    self.layout.k,
                    self.layout.v,
                    self.layout.attn,
                    spec,
                    0,
                    0,
                    width,
                    false,
                    false,
                )
                .map_err(|error| format!("the audio tower's device attention failed: {error}"))?,
        }
        layer.output.record(
            &self.ops,
            commands,
            &self.layout,
            self.layout.attn,
            self.layout.projection,
            tokens,
            width,
        )?;
        self.record_bias(
            commands,
            self.layout.projection,
            layer.constants.output_bias,
            tokens,
        )?;
        self.record_residual(
            commands,
            self.layout.x,
            self.layout.projection,
            tokens,
            width,
        )?;
        self.record_norm(
            commands,
            self.layout.x,
            self.layout.normed,
            &layer.constants.norm2,
            tokens,
        )?;
        layer.up.record(
            &self.ops,
            commands,
            &self.layout,
            self.layout.normed,
            self.layout.up,
            tokens,
            self.ffn,
        )?;
        self.record_gelu(commands, self.layout.up, layer.constants.up_bias, tokens)?;
        layer.down.record(
            &self.ops,
            commands,
            &self.layout,
            self.layout.up,
            self.layout.down,
            tokens,
            width,
        )?;
        self.record_bias(
            commands,
            self.layout.down,
            layer.constants.down_bias,
            tokens,
        )?;
        self.record_residual(commands, self.layout.x, self.layout.down, tokens, width)
    }

    fn record_projector(
        &self,
        commands: &mut TokenCommands<'_>,
        tokens: usize,
    ) -> Result<(), String> {
        self.record_norm(
            commands,
            self.layout.x,
            self.layout.normed,
            &self.post_ln,
            tokens,
        )?;
        self.projector_1.record(
            &self.ops,
            commands,
            &self.layout,
            self.layout.normed,
            self.projector_mid,
            tokens,
            self.projector_width,
        )?;
        self.record_gelu(commands, self.projector_mid, self.projector_1_bias, tokens)?;
        self.projector_2.record(
            &self.ops,
            commands,
            &self.layout,
            self.projector_mid,
            self.layout.logits,
            tokens,
            self.projection,
        )?;
        self.record_bias(commands, self.layout.logits, self.projector_2_bias, tokens)
    }

    /// The host's attention, on the device.
    ///
    /// The exact shader materializes the attention the way the host does:
    /// one workgroup per (head, query token), the row of scores in the
    /// workgroup's memory, the softmax's sum in token order, and the values
    /// contracted across the tokens.
    fn record_exact_attention(
        &self,
        commands: &mut TokenCommands<'_>,
        shader: usize,
        tokens: usize,
        scale: f32,
    ) -> Result<(), String> {
        if tokens > ATTENTION_EXACT_MAX_TOKENS {
            return Err(format!(
                "the exact attention holds {ATTENTION_EXACT_MAX_TOKENS} tokens, not {tokens}"
            ));
        }
        self.ops
            .record_custom(
                commands,
                shader,
                None,
                &[
                    word(self.layout.q),
                    word(self.layout.k),
                    word(self.layout.v),
                    word(self.layout.attn),
                    self.heads as u32,
                    self.head_dim as u32,
                    tokens as u32,
                    self.hidden as u32,
                    scale.to_bits(),
                ],
                [self.heads as u32, tokens as u32, 1],
            )
            .map_err(|error| format!("the audio tower's device attention failed: {error}"))
    }

    fn record_norm(
        &self,
        commands: &mut TokenCommands<'_>,
        input: ArenaRegion,
        output: ArenaRegion,
        norm: &Norm,
        rows: usize,
    ) -> Result<(), String> {
        let width = norm.weight.size / 4;
        self.ops
            .record_custom(
                commands,
                self.layer_norm,
                None,
                &[
                    word(input),
                    word(output),
                    word(norm.weight),
                    word(norm.bias),
                    width as u32,
                    norm.eps.to_bits(),
                ],
                [rows as u32, 1, 1],
            )
            .map_err(|error| format!("the audio tower's device layer norm failed: {error}"))
    }

    fn record_bias(
        &self,
        commands: &mut TokenCommands<'_>,
        target: ArenaRegion,
        bias: ArenaRegion,
        rows: usize,
    ) -> Result<(), String> {
        let width = bias.size / 4;
        self.ops
            .record_custom(
                commands,
                self.add_bias,
                None,
                &[word(target), word(bias), width as u32],
                [width.div_ceil(64) as u32, rows as u32, 1],
            )
            .map_err(|error| format!("the audio tower's device bias failed: {error}"))
    }

    fn record_gelu(
        &self,
        commands: &mut TokenCommands<'_>,
        target: ArenaRegion,
        bias: ArenaRegion,
        rows: usize,
    ) -> Result<(), String> {
        let width = bias.size / 4;
        self.ops
            .record_custom(
                commands,
                self.gelu,
                None,
                &[word(target), word(bias), width as u32],
                [width.div_ceil(64) as u32, 1, rows as u32],
            )
            .map_err(|error| format!("the audio tower's device GELU failed: {error}"))
    }

    fn record_residual(
        &self,
        commands: &mut TokenCommands<'_>,
        target: ArenaRegion,
        addition: ArenaRegion,
        rows: usize,
        width: usize,
    ) -> Result<(), String> {
        self.ops
            .record_add(commands, target, addition, rows * width)
            .map_err(|error| format!("the audio tower's device residual failed: {error}"))
    }
}

/// The arena word of a region: the shaders address the arena in words.
fn word(region: ArenaRegion) -> u32 {
    (region.offset / 4) as u32
}

/// Whether the device's projection for this weight reproduces the host's
/// contract.
///
/// The float formats do: with the exact LayerNorm, the exact GELU and the
/// exact attention, the projections and the attention agree with the host,
/// and the embeddings are 7.6e-7 apart -- the float weights' own reduction
/// order.  They also pass without the exact path, since the fast shaders
/// agree with the host to about 1e-6, which is inside the gate.
///
/// The Q8_0 format does too, and **bit for bit** (COMPLETED_NOTES §1.15).  It was the
/// hard one: the activation's int8 bytes carry 8 bits, so a value that
/// moves by one ULP can cross a rounding boundary and change its byte, and
/// one flipped byte changes its row by about 2e-4.  It took the host's
/// LayerNorm, the host's GELU and the host's attention -- all three
/// transcribed, all three the same on every platform -- to get the two
/// sides' activations to quantize to the same bytes.  Once they do, the
/// rest is exact: the products of int8 bytes sum exactly, so the device's
/// tiled reduction cannot show.
///
/// But the bytes are the attention's softmax to decide, so Q8_0 needs the
/// **exact** path: without it the device's softmax is online, the host's is
/// materialized, and they differ enough to flip a byte.  The exact path
/// needs `shaderFloat64`, so `exact` gates Q8_0.
fn has_device_contract(ggml_type: crate::core::tensor::GGMLType, exact: bool) -> bool {
    match ggml_type {
        crate::core::tensor::GGMLType::F16 | crate::core::tensor::GGMLType::BF16 => true,
        crate::core::tensor::GGMLType::Q8_0 => exact,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::has_device_contract;
    use crate::core::tensor::GGMLType;

    /// The format gate, and the `shaderFloat64` gate behind it.
    ///
    /// The float weights pass either way: the fast shaders agree with the
    /// host to about 1e-6, which is inside the tower's gate.
    ///
    /// Q8_0 does **not**.  Its activations quantize to int8 bytes, and it is
    /// the attention's softmax that decides those bytes: the device's online
    /// softmax and the host's materialized one differ enough to flip one,
    /// and a flipped byte moves the tower's embeddings by 3.7%.  So the
    /// quantized tower needs the exact path, and the exact path needs
    /// `shaderFloat64`.  A device without it keeps the Q8_0 tower on the
    /// host rather than computing a different model's numbers.
    #[test]
    fn the_quantized_tower_needs_the_exact_path() {
        assert!(has_device_contract(GGMLType::F16, true));
        assert!(has_device_contract(GGMLType::F16, false));
        assert!(has_device_contract(GGMLType::BF16, true));
        assert!(has_device_contract(GGMLType::BF16, false));
        assert!(has_device_contract(GGMLType::Q8_0, true));
        assert!(!has_device_contract(GGMLType::Q8_0, false));
        // A format with no device contract at all.
        assert!(!has_device_contract(GGMLType::F32, true));
        assert!(!has_device_contract(GGMLType::Q4K, true));
    }
}
