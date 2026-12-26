//! Session-local streaming projections. All offsets count F32 elements.
//! Finish uploads before taking the command lock, including on discrete GPUs.
use crate::{
    compute::{ComputePolicy, UsedBackend},
    core::tensor::{GGMLType, TensorSource},
    ops::nn::{load_float_values, AttentionSpec},
    vulkan::{
        file_weights::FileWeights,
        ops::{ArenaRegion, GpuWeightFormat, OperatorBindings, Qwen3Ops, TokenCommands},
        qwen3::UploadedBuffers,
        VulkanContext, VulkanError,
    },
};

type Result<T> = std::result::Result<T, String>;

pub(super) fn vk<T>(value: std::result::Result<T, VulkanError>) -> Result<T> {
    value.map_err(|e| e.to_string())
}

/// Fused towers are optional on Apple UMA. A failed Auto attempt has
/// not published any rows, so the projection path can replay the input.
pub(super) fn tower(
    run: impl FnOnce(&'static VulkanContext) -> Result<Vec<f32>>,
) -> Result<Option<Vec<f32>>> {
    let policy = ComputePolicy::legacy();
    let Some(ctx) = policy
        .context()
        .map_err(|e| e.to_string())?
        .filter(|ctx| ctx.is_apple_integrated())
    else {
        return Ok(None);
    };
    match run(ctx) {
        Ok(rows) => Ok(Some(rows)),
        Err(e) if policy == ComputePolicy::Auto => {
            eprintln!("[GPU] MiniCPM-o retrying individual projections: {e}");
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

pub(super) struct Device {
    pub ops: Qwen3Ops<'static>,
    weights: UploadedBuffers,
    file: FileWeights,
    affine: usize,
    norm: usize,
    params: usize,
}

pub(super) struct Matrix {
    binding: OperatorBindings,
    input: usize,
    output: usize,
    packed: bool,
    pub bias: usize,
}

pub(super) struct Norm {
    pub scale: usize,
    pub bias: usize,
    pub width: usize,
}

#[derive(Clone, Copy)]
pub(super) enum Post {
    Linear,
    Relu,
    Gelu,
    Silu,
    Leaky,
    AdaLn,
    Residual(usize),
}

pub(super) fn region(at: usize, count: usize) -> ArenaRegion {
    ArenaRegion {
        offset: at * 4,
        size: count * 4,
    }
}

impl Device {
    pub fn new(
        s: &dyn TensorSource,
        context: &'static VulkanContext,
        scratch: usize,
        params: usize,
        matrices: usize,
    ) -> Result<Self> {
        let mut ops = vk(Qwen3Ops::new_with_size(
            context,
            (scratch + params) * 4,
            matrices + 1,
        ))?;
        let affine = vk(ops.add_shader(include_bytes!("../../../shaders/bin/stream_affine.spv")))?;
        let norm = vk(ops.add_shader(include_bytes!("../../../shaders/bin/stream_norm.spv")))?;
        let file = vk(FileWeights::streaming(context, s.mapped_file(), None))?;
        Ok(Self {
            ops,
            file,
            weights: UploadedBuffers::new(context),
            affine,
            norm,
            params: scratch,
        })
    }

    pub fn write(&self, at: usize, data: &[f32]) -> Result<()> {
        vk(self.ops.write_f32(region(at, data.len()), data))
    }

    pub fn read(&self, at: usize, len: usize) -> Result<&[f32]> {
        vk(self.ops.read_f32(region(at, len), len))
    }

    pub fn parameter(
        &mut self,
        source: &dyn TensorSource,
        key: &str,
        width: usize,
    ) -> Result<usize> {
        self.load_param(source, key, &[width as u64])
    }

    pub fn load_param(
        &mut self,
        source: &dyn TensorSource,
        key: &str,
        dims: &[u64],
    ) -> Result<usize> {
        let at = self.params;
        let values = load_float_values(source, key, dims)?;
        self.write(at, &values)?;
        self.params += values.len();
        Ok(at)
    }

    pub fn load_norm(
        &mut self,
        source: &dyn TensorSource,
        name: &str,
        width: usize,
    ) -> Result<Norm> {
        Ok(Norm {
            scale: self.parameter(source, &format!("{name}.weight"), width)?,
            bias: self.parameter(source, &format!("{name}.bias"), width)?,
            width,
        })
    }

    pub fn load(
        &mut self,
        source: &dyn TensorSource,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Matrix> {
        self.load_matrix(
            source,
            name,
            input,
            output,
            bias,
            &[input as u64, output as u64],
        )
    }

    pub fn filter(
        &mut self,
        source: &dyn TensorSource,
        name: &str,
        width: usize,
        kernel: usize,
    ) -> Result<Matrix> {
        let m = self.load_matrix(
            source,
            name,
            kernel * width,
            width,
            true,
            &[kernel as u64, width as u64, width as u64],
        )?;
        if m.packed {
            return Err(format!("Expected F32 convolution: {name}"));
        }
        Ok(m)
    }

    pub fn audio_filter(
        &mut self,
        source: &dyn TensorSource,
        name: &str,
        width: usize,
        output: usize,
        packed: bool,
    ) -> Result<(Matrix, usize)> {
        let m = self.load_matrix(
            source,
            name,
            3 * width,
            output,
            false,
            &[3, width as u64, output as u64],
        )?;
        let key = format!("{name}.bias");
        let bias = source
            .tensor_info(&key)
            .ok_or_else(|| format!("Missing {key}"))?;
        if m.packed != packed || (bias.dims != [output as u64] && bias.dims != [1, output as u64]) {
            return Err(format!("Invalid audio convolution: {name}"));
        }
        Ok((m, self.load_param(source, &key, &bias.dims)?))
    }

    fn load_matrix(
        &mut self,
        source: &dyn TensorSource,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
        dims: &[u64],
    ) -> Result<Matrix> {
        let key = format!("{name}.weight");
        let info = source
            .tensor_info(&key)
            .ok_or_else(|| format!("Missing {key}"))?;
        let data = source
            .tensor_slice(&key)
            .ok_or_else(|| format!("Missing {key}"))?;
        if info.dims != dims
            || !matches!(info.ggml_type, GGMLType::F16 | GGMLType::F32)
            || info.checked_nbytes() != Some(data.len() as u64)
            || !input.is_multiple_of(8)
            || !output.is_multiple_of(4)
        {
            return Err(format!("Invalid streaming projection {key}"));
        }
        let view = vk(self.weights.upload_or_import(&self.file, data))?;
        let format = vk(GpuWeightFormat::from_ggml_type(info.ggml_type))?;
        Ok(Matrix {
            binding: vk(self.ops.bind_weight_ranges(&[view], &[format]))?,
            input,
            output,
            packed: info.ggml_type == GGMLType::F16,
            bias: if bias {
                self.parameter(source, &format!("{name}.bias"), output)?
            } else {
                0
            },
        })
    }

    pub fn begin(&self) -> Result<TokenCommands<'static>> {
        vk(TokenCommands::begin(self.weights.context()))
    }

    pub fn linear(
        &self,
        commands: &TokenCommands<'_>,
        matrix: &Matrix,
        src: usize,
        dst: usize,
        rows: usize,
        post: Post,
    ) -> Result<()> {
        if !src.is_multiple_of(4) || !dst.is_multiple_of(4) {
            return Err("Unaligned streaming projection".into());
        }
        for (at, len) in [(src, rows * matrix.input), (dst, rows * matrix.output)] {
            vk(self
                .ops
                .f32_word(region(at, len), len, "streaming projection"))?;
        }
        let activation = match post {
            Post::Relu => 1,
            Post::Gelu => 2,
            Post::Silu => 3,
            Post::Leaky => 4,
            Post::AdaLn => 5,
            _ => 0,
        };
        let gain = if let Post::Residual(at) = post { at } else { 0 };
        vk(self.ops.record_custom(
            commands,
            self.affine,
            Some(matrix.binding),
            &[
                src,
                dst,
                rows,
                matrix.input,
                matrix.output,
                matrix.packed as usize,
                matrix.bias,
                activation,
                matches!(post, Post::Residual(_)) as usize,
                gain,
            ]
            .map(|v| v as u32),
            [
                matrix.output.div_ceil(32) as u32,
                rows.div_ceil(32) as u32,
                1,
            ],
        ))
    }

    pub fn norm(
        &self,
        commands: &TokenCommands<'_>,
        norm: &Norm,
        src: usize,
        dst: usize,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        vk(self.ops.record_custom(
            commands,
            self.norm,
            None,
            &[
                src as u32,
                dst as u32,
                norm.width as u32,
                norm.scale as u32,
                norm.bias as u32,
                eps.to_bits(),
            ],
            [rows as u32, 1, 1],
        ))
    }

    pub fn attend(
        &self,
        commands: &TokenCommands<'_>,
        [q, k, v, out]: [usize; 4],
        [width, head_dim]: [usize; 2],
        rows: usize,
        keys: usize,
    ) -> Result<()> {
        let spec = AttentionSpec {
            query_tokens: rows,
            key_tokens: keys,
            query_heads: width / head_dim,
            key_value_heads: width / head_dim,
            head_dim,
            causal: false,
            scale: (head_dim as f32).sqrt().recip(),
        };
        vk(self.ops.record_online_attention(
            commands,
            region(q, rows * width),
            region(k, keys * width),
            region(v, keys * width),
            region(out, rows * width),
            spec,
            0,
            0,
            width,
            false,
            false,
        ))
    }

    pub fn finish(
        &self,
        commands: TokenCommands<'_>,
        scope: &str,
        rows: usize,
        at: usize,
        count: usize,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.; count];
        vk(self
            .ops
            .submit_read_f32(commands, region(at, count), &mut out))?;
        ComputePolicy::legacy().trace(scope, UsedBackend::Vulkan, rows);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(format!("Non-finite {scope} result"));
        }
        Ok(out)
    }
}
