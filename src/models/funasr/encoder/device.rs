//! Resident SAN-M and adaptor command recording using the shared projection arena.
use super::{AdpLayer, FunAsrEncoder, LayerNorm, Linear, SanmLayer};
use crate::compute::{linear::LinearBinding, ComputePolicy, UsedBackend};
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::AttentionSpec;
use crate::vulkan::ops::{
    f32_region, require_online_attention, ArenaRegion, BatchedLinearLayout, BatchedLinearRuntime,
    ResidentLinear, TokenCommands,
};
use crate::vulkan::{VulkanContext, VulkanError};

struct Constants {
    region: ArenaRegion,
    values: Vec<f32>,
}

impl Constants {
    fn push(&mut self, values: &[f32]) -> Result<ArenaRegion, VulkanError> {
        let offset = self
            .values
            .len()
            .checked_mul(4)
            .ok_or(VulkanError::OutOfMemory)?;
        let size = values
            .len()
            .checked_mul(4)
            .ok_or(VulkanError::OutOfMemory)?;
        if offset
            .checked_add(size)
            .is_none_or(|end| end > self.region.size)
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid SAN-M constant storage".into(),
            ));
        }
        self.values.extend_from_slice(values);
        Ok(ArenaRegion {
            offset: self.region.offset + offset,
            size,
        })
    }
}

#[derive(Clone, Copy)]
struct Projection {
    linear: ResidentLinear,
    bias: ArenaRegion,
    width: usize,
}

#[derive(Clone, Copy)]
struct Norm {
    weight: ArenaRegion,
    bias: ArenaRegion,
    width: usize,
}

struct Sanm {
    norm1: Norm,
    qkv: Projection,
    fsmn: ArenaRegion,
    output: Projection,
    norm2: Norm,
    ff: [Projection; 2],
}

struct AdaptorBlock {
    norm1: Norm,
    qkv: [Projection; 3],
    output: Projection,
    norm2: Norm,
    ff: [Projection; 2],
}

struct Builder<'a> {
    runtime: BatchedLinearRuntime,
    constants: Constants,
    pool: &'a ComputePool,
}

impl Builder<'_> {
    fn linear(&mut self, linear: &Linear) -> Result<Projection, VulkanError> {
        if linear.bias.len() != linear.out_dim {
            return Err(VulkanError::UnsupportedShape(
                "SAN-M bias length mismatch".into(),
            ));
        }
        Ok(Projection {
            linear: self.runtime.bind_linear(
                LinearBinding::forward_preserving_f16(&linear.weight),
                Some(self.pool),
            )?,
            bias: self.constants.push(&linear.bias)?,
            width: linear.out_dim,
        })
    }

    fn norm(&mut self, norm: &LayerNorm) -> Result<Norm, VulkanError> {
        if norm.weight.len() != norm.dim || norm.bias.len() != norm.dim {
            return Err(VulkanError::UnsupportedShape(
                "SAN-M LayerNorm length mismatch".into(),
            ));
        }
        Ok(Norm {
            weight: self.constants.push(&norm.weight)?,
            bias: self.constants.push(&norm.bias)?,
            width: norm.dim,
        })
    }

    fn sanm(&mut self, layer: &SanmLayer) -> Result<Sanm, VulkanError> {
        Ok(Sanm {
            norm1: self.norm(&layer.norm1)?,
            qkv: self.linear(&layer.qkv)?,
            fsmn: self.constants.push(&layer.fsmn)?,
            output: self.linear(&layer.linear_out)?,
            norm2: self.norm(&layer.norm2)?,
            ff: [self.linear(&layer.ff_w1)?, self.linear(&layer.ff_w2)?],
        })
    }

    fn adaptor(&mut self, layer: &AdpLayer) -> Result<AdaptorBlock, VulkanError> {
        Ok(AdaptorBlock {
            norm1: self.norm(&layer.norm1)?,
            qkv: [
                self.linear(&layer.q)?,
                self.linear(&layer.k)?,
                self.linear(&layer.v)?,
            ],
            output: self.linear(&layer.linear_out)?,
            norm2: self.norm(&layer.norm2)?,
            ff: [self.linear(&layer.ff_w1)?, self.linear(&layer.ff_w2)?],
        })
    }
}

pub(super) struct DeviceEncoder {
    runtime: BatchedLinearRuntime,
    capacity: usize,
    config: super::FunAsrConfig,
    sanm: Vec<Sanm>,
    after_norm: Norm,
    tp_norm: Norm,
    adaptor: [Projection; 2],
    blocks: Vec<AdaptorBlock>,
    x: ArenaRegion,
    h: ArenaRegion,
    normed: ArenaRegion,
    qkv: ArenaRegion,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    status: ArenaRegion,
    bias_pipeline: usize,
    norm_pipeline: usize,
    fsmn_pipeline: usize,
    split_pipeline: usize,
}

impl DeviceEncoder {
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn new(
        model: &FunAsrEncoder,
        context: &'static VulkanContext,
        frames: usize,
        previous: Option<Self>,
    ) -> Result<Self, VulkanError> {
        require_online_attention(context)?;
        // A 30-second request has at most 500 LFR frames. Reserve this arena once
        // so different normal request lengths reuse the same bound weights.
        let capacity = frames
            .max(512)
            .checked_next_power_of_two()
            .ok_or(VulkanError::OutOfMemory)?;
        let weights = model.linear_weights();
        let width = weights
            .iter()
            .map(|weight| weight.in_dim.max(weight.out_dim))
            .max()
            .ok_or_else(|| VulkanError::UnsupportedShape("empty SAN-M weights".into()))?;
        let layers = std::iter::once(&model.enc0)
            .chain(&model.encoders)
            .chain(&model.tp_encoders);
        let norms = layers
            .clone()
            .flat_map(|layer| [&layer.norm1, &layer.norm2])
            .chain([&model.after_norm, &model.tp_norm])
            .chain(
                model
                    .adaptor
                    .blocks
                    .iter()
                    .flat_map(|layer| [&layer.norm1, &layer.norm2]),
            );
        let count = weights
            .iter()
            .map(|w| w.bias.len())
            .chain(norms.flat_map(|norm| [norm.weight.len(), norm.bias.len()]))
            .chain(layers.clone().map(|layer| layer.fsmn.len()))
            .try_fold(0usize, |count, n| {
                count.checked_add(n).ok_or(VulkanError::OutOfMemory)
            })?;
        let mut layout = BatchedLinearLayout::with_output_slots(capacity, width, width, 6)?;
        let x = layout.input;
        let h = layout.output_slot(0)?;
        let normed = layout.output_slot(1)?;
        let qkv = layout.output_slot(2)?;
        let q = layout.output_slot(3)?;
        let k = layout.output_slot(4)?;
        let v = layout.output_slot(5)?;
        let status = f32_region(&mut layout.size, 1)?;
        let constants = f32_region(&mut layout.size, count)?;
        let descriptors = weights
            .len()
            .checked_add(1)
            .ok_or(VulkanError::OutOfMemory)?;
        let runtime = match previous {
            Some(previous) if std::ptr::eq(previous.runtime.ops().device(), context) => {
                previous.runtime.rebind_layout(layout, descriptors)?
            }
            _ => BatchedLinearRuntime::with_layout(context, layout, descriptors)?,
        };
        let mut builder = Builder {
            runtime,
            constants: Constants {
                region: constants,
                values: Vec::with_capacity(count),
            },
            pool: &model.pool,
        };
        let sanm = layers
            .map(|layer| builder.sanm(layer))
            .collect::<Result<Vec<_>, _>>()?;
        let after_norm = builder.norm(&model.after_norm)?;
        let tp_norm = builder.norm(&model.tp_norm)?;
        let adaptor = [
            builder.linear(&model.adaptor.linear1)?,
            builder.linear(&model.adaptor.linear2)?,
        ];
        let blocks = model
            .adaptor
            .blocks
            .iter()
            .map(|layer| builder.adaptor(layer))
            .collect::<Result<Vec<_>, _>>()?;
        let mut runtime = builder.runtime;
        let ops = runtime.ops_mut();
        let bias_pipeline =
            ops.add_shader(include_bytes!("../../../../shaders/bin/bias_relu.spv"))?;
        let norm_pipeline = ops.add_shader(include_bytes!(
            "../../../../shaders/bin/layer_norm_rows.spv"
        ))?;
        let fsmn_pipeline =
            ops.add_shader(include_bytes!("../../../../shaders/bin/fsmn_shift.spv"))?;
        let split_pipeline =
            ops.add_shader(include_bytes!("../../../../shaders/bin/split_qkv_rows.spv"))?;
        ops.write_f32(constants, &builder.constants.values)?;
        Ok(Self {
            runtime,
            capacity,
            config: model.config,
            sanm,
            after_norm,
            tp_norm,
            adaptor,
            blocks,
            x,
            h,
            normed,
            qkv,
            q,
            k,
            v,
            status,
            bias_pipeline,
            norm_pipeline,
            fsmn_pipeline,
            split_pipeline,
        })
    }

    fn norm(
        &self,
        commands: &TokenCommands<'_>,
        norm: Norm,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.runtime.ops().record_layer_norm_rows(
            commands,
            self.norm_pipeline,
            input,
            output,
            norm.weight,
            norm.bias,
            norm.width,
            rows,
            self.config.layer_norm_eps,
        )?;
        commands.mark("encoder.layer_norm");
        Ok(())
    }

    fn linear(
        &self,
        commands: &TokenCommands<'_>,
        projection: Projection,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        relu: bool,
    ) -> Result<(), VulkanError> {
        self.runtime
            .record_linear(commands, projection.linear, input, output, rows)?;
        commands.mark("encoder.matmul");
        self.runtime.ops().record_bias_activation(
            commands,
            self.bias_pipeline,
            output,
            projection.bias,
            self.status,
            projection.width,
            rows,
            relu,
        )?;
        commands.mark("encoder.bias_relu");
        Ok(())
    }

    fn attention(
        &self,
        commands: &TokenCommands<'_>,
        rows: usize,
        width: usize,
        heads: usize,
    ) -> Result<(), VulkanError> {
        if heads == 0 || width % heads != 0 {
            return Err(VulkanError::UnsupportedShape(
                "invalid SAN-M attention geometry".into(),
            ));
        }
        let head_dim = width / heads;
        let spec = AttentionSpec {
            query_tokens: rows,
            key_tokens: rows,
            query_heads: heads,
            key_value_heads: heads,
            head_dim,
            causal: false,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        self.runtime.ops().record_online_attention(
            commands,
            self.q,
            self.k,
            self.v,
            self.normed,
            spec,
            0,
            0,
            width,
            false,
            false,
        )?;
        commands.mark("encoder.attention");
        Ok(())
    }

    fn ffn(
        &self,
        commands: &TokenCommands<'_>,
        norm: Norm,
        ff: [Projection; 2],
        h: ArenaRegion,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.norm(commands, norm, h, self.normed, rows)?;
        self.linear(commands, ff[0], self.normed, self.qkv, rows, true)?;
        self.linear(commands, ff[1], self.qkv, self.q, rows, false)?;
        self.runtime
            .ops()
            .record_add_rows(commands, h, self.q, ff[1].width, rows)?;
        commands.mark("encoder.residual");
        Ok(())
    }

    pub(super) fn forward(
        &mut self,
        input: &[f32],
        rows: usize,
        policy: ComputePolicy,
    ) -> Result<Vec<f32>, VulkanError> {
        if rows == 0
            || rows > self.capacity
            || rows.checked_mul(self.config.input_size) != Some(input.len())
            || input.iter().any(|x| !x.is_finite())
        {
            return Err(VulkanError::UnsupportedShape("invalid SAN-M input".into()));
        }
        let ops = self.runtime.ops();
        ops.write_f32(self.x, input)?;
        ops.write_f32(self.status, &[0.0])?;
        let mut commands = TokenCommands::begin(ops.device())?;
        let mut x = self.x;
        let mut h = self.h;
        let width = self.config.output_size;
        for (index, layer) in self.sanm.iter().enumerate() {
            self.norm(&commands, layer.norm1, x, self.normed, rows)?;
            self.linear(&commands, layer.qkv, self.normed, self.qkv, rows, false)?;
            ops.record_split_qkv_rows(
                &commands,
                self.split_pipeline,
                self.qkv,
                [self.q, self.k, self.v],
                width,
                rows,
            )?;
            commands.mark("encoder.split_qkv");
            ops.record_fsmn_shift(
                &commands,
                self.fsmn_pipeline,
                self.v,
                self.qkv,
                layer.fsmn,
                width,
                rows,
                self.config.kernel_size,
            )?;
            commands.mark("encoder.fsmn");
            self.attention(&commands, rows, width, self.config.attention_heads)?;
            self.linear(&commands, layer.output, self.normed, h, rows, false)?;
            ops.record_add_rows(&commands, h, self.qkv, width, rows)?;
            if index != 0 {
                ops.record_add_rows(&commands, h, x, width, rows)?;
            }
            commands.mark("encoder.residual");
            self.ffn(&commands, layer.norm2, layer.ff, h, rows)?;
            std::mem::swap(&mut x, &mut h);
            if index + 1 == self.config.num_blocks {
                self.norm(&commands, self.after_norm, x, h, rows)?;
                std::mem::swap(&mut x, &mut h);
            }
            // Keep command recordings bounded on drivers with long-command limits.
            if (index + 1) % 8 == 0 {
                commands = commands.flush()?;
            }
        }
        self.norm(&commands, self.tp_norm, x, h, rows)?;
        self.linear(&commands, self.adaptor[0], h, self.qkv, rows, true)?;
        self.linear(&commands, self.adaptor[1], self.qkv, x, rows, false)?;
        let width = self.config.adp_llm_dim;
        for layer in &self.blocks {
            self.norm(&commands, layer.norm1, x, self.normed, rows)?;
            for (projection, target) in layer.qkv.into_iter().zip([self.q, self.k, self.v]) {
                self.linear(&commands, projection, self.normed, target, rows, false)?;
            }
            self.attention(&commands, rows, width, self.config.adp_attention_heads)?;
            self.linear(&commands, layer.output, self.normed, h, rows, false)?;
            ops.record_add_rows(&commands, h, x, width, rows)?;
            commands.mark("encoder.residual");
            self.ffn(&commands, layer.norm2, layer.ff, h, rows)?;
            std::mem::swap(&mut x, &mut h);
        }
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        if ops.read_f32(self.status, 1)?[0].to_bits() != 0 {
            return Err(VulkanError::InitFailed(
                "non-finite SAN-M projection".into(),
            ));
        }
        let output = ops.read_f32(x, rows.checked_mul(width).ok_or(VulkanError::OutOfMemory)?)?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err(VulkanError::InitFailed("non-finite SAN-M output".into()));
        }
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "compute funasr_resident projections={} attention={}",
                self.sanm.len() * 4 + 2 + self.blocks.len() * 6,
                self.sanm.len() + self.blocks.len()
            );
        }
        policy.trace("funasr_resident_encoder", UsedBackend::Vulkan, rows);
        Ok(output.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::ops::Qwen3Ops;

    #[test]
    #[ignore = "requires a bundled FunASR GGUF and a Vulkan device"]
    fn resident_encoder_resize_reuses_weights() {
        let path = std::env::var("FUNASR_MLT_GGUF").expect("FUNASR_MLT_GGUF is required");
        let source = std::sync::Arc::new(
            crate::core::loader::GGUFLoader::from_file(std::path::Path::new(&path)).unwrap(),
        );
        let (encoder, _) = crate::models::funasr::bundled_sources(source).unwrap();
        let model = FunAsrEncoder::new(encoder, std::sync::Arc::new(ComputePool::new(8))).unwrap();
        let context = crate::vulkan::leaked_test_context();
        let rows = 77;
        let input: Vec<_> = (0..rows * model.config.input_size)
            .map(|i| ((i % 113) as f32 - 56.0) * 0.01)
            .collect();
        let mut first = DeviceEncoder::new(&model, context, rows, None).unwrap();
        let reference = first.forward(&input, rows, ComputePolicy::Vulkan).unwrap();
        let before = context.compute_stats();
        let mut grown = DeviceEncoder::new(&model, context, 513, Some(first)).unwrap();
        let actual = grown.forward(&input, rows, ComputePolicy::Vulkan).unwrap();
        let after = context.compute_stats();
        assert_eq!(grown.capacity(), 1024);
        assert_eq!(before.static_upload_bytes, after.static_upload_bytes);
        assert_eq!(before.static_uploads, after.static_uploads);
        assert_eq!(reference, actual);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn resident_sanm_row_ops_match_cpu() {
        let rows = 3;
        let width = 2;
        let mut size = 0;
        let input = f32_region(&mut size, rows * width).unwrap();
        let normalized = f32_region(&mut size, rows * width).unwrap();
        let scale = f32_region(&mut size, width).unwrap();
        let bias = f32_region(&mut size, width).unwrap();
        let fsmn = f32_region(&mut size, rows * width).unwrap();
        let weights = f32_region(&mut size, 3 * width).unwrap();
        let qkv = f32_region(&mut size, rows * width * 3).unwrap();
        let q = f32_region(&mut size, rows * width).unwrap();
        let k = f32_region(&mut size, rows * width).unwrap();
        let v = f32_region(&mut size, rows * width).unwrap();
        let context = crate::vulkan::leaked_test_context();
        let mut ops = Qwen3Ops::new_with_size(context, size, 1).unwrap();
        let norm_pipeline = ops
            .add_shader(include_bytes!(
                "../../../../shaders/bin/layer_norm_rows.spv"
            ))
            .unwrap();
        let fsmn_pipeline = ops
            .add_shader(include_bytes!("../../../../shaders/bin/fsmn_shift.spv"))
            .unwrap();
        let split_pipeline = ops
            .add_shader(include_bytes!("../../../../shaders/bin/split_qkv_rows.spv"))
            .unwrap();
        let values = [1e-6, -1e-6, 2e-6, 3e-6, -1.0, 2.0];
        let norm = LayerNorm {
            weight: vec![2.0, 3.0],
            bias: vec![0.5, -0.5],
            dim: width,
        };
        let taps = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let fused: Vec<_> = (0..rows * width * 3).map(|i| i as f32).collect();
        ops.write_f32(input, &values).unwrap();
        ops.write_f32(scale, &norm.weight).unwrap();
        ops.write_f32(bias, &norm.bias).unwrap();
        ops.write_f32(weights, &taps).unwrap();
        ops.write_f32(qkv, &fused).unwrap();
        let mut commands = TokenCommands::begin(context).unwrap();
        ops.record_layer_norm_rows(
            &commands,
            norm_pipeline,
            input,
            normalized,
            scale,
            bias,
            width,
            rows,
            1e-12,
        )
        .unwrap();
        ops.record_fsmn_shift(
            &commands,
            fsmn_pipeline,
            input,
            fsmn,
            weights,
            width,
            rows,
            3,
        )
        .unwrap();
        ops.record_split_qkv_rows(&commands, split_pipeline, qkv, [q, k, v], width, rows)
            .unwrap();
        commands.host_reads_arena();
        commands.submit_and_wait().unwrap();
        let pool = ComputePool::new(1);
        let expected_norm = super::super::layernorm_fwd_eps(&norm, &values, rows, &pool, 1e-12);
        let expected_fsmn =
            super::super::fsmn_shift_accumulate(&values, rows, width, 3, &taps, &pool);
        for (region, expected) in [(normalized, expected_norm), (fsmn, expected_fsmn)] {
            assert!(ops
                .read_f32(region, expected.len())
                .unwrap()
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-5));
        }
        let (expected_q, expected_k, expected_v) = super::super::split_qkv(&fused, rows, width);
        for (region, expected) in [(q, expected_q), (k, expected_k), (v, expected_v)] {
            assert_eq!(ops.read_f32(region, expected.len()).unwrap(), expected);
        }
    }
}
