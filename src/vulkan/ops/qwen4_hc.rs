//! Stateless Qwen4 final-mixer and vocabulary projection island.
//! No model routing or recurrent state lives here.

use super::{
    as_u32, f32_bytes, f32_region, q8_dot_mode, row_word, ArenaRegion, BatchedLinearLayout,
    BatchedLinearRuntime, GpuMatmulMode, GpuMatmulSpec, GpuWeightFormat, OperatorBindings,
    VulkanContext, VulkanError,
};
use crate::ops::kernel::Weight;
use crate::vulkan::GpuBuffer;

const ELEMENTWISE: &[u8] = include_bytes!("../../../shaders/bin/qwen4_hc_elementwise.spv");
/// The mixer projection kernel that splits the reduction axis across the
/// lanes of a workgroup.
///
/// It is opt-in: the float accumulation is no longer serial over the blocks
/// of a row, so the numbers differ from the generic kernel in the last bits
/// of every layer, and the MoE top-k boundary can move with them.
const SPLIT_K: &[u8] = include_bytes!("../../../shaders/bin/qwen4_hc_split_k.spv");

/// True when the mixer projections should split their reduction axis.
pub(crate) fn split_k_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RMI_QWEN4_VULKAN_HC_SPLIT_K")
            .map(|value| value != "0")
            .unwrap_or(false)
    })
}

struct Projection {
    bindings: OperatorBindings,
    spec: GpuMatmulSpec,
    input_width: usize,
    output_width: usize,
}

impl Projection {
    fn new(
        runtime: &mut BatchedLinearRuntime,
        weight: &Weight<'_>,
        rows: usize,
    ) -> Result<Self, VulkanError> {
        Self::with_mode(runtime, weight, rows, GpuMatmulMode::Prepared)
    }

    /// A projection with an explicit numerical mode.
    ///
    /// The injection projection reads the activation the low-rank projection
    /// already quantized, so it runs in the pre-quantized mode and skips a
    /// quantization that would produce the same bytes.
    fn with_mode(
        runtime: &mut BatchedLinearRuntime,
        weight: &Weight<'_>,
        rows: usize,
        mode: GpuMatmulMode,
    ) -> Result<Self, VulkanError> {
        let base = GpuMatmulSpec::prepared(weight)?;
        let spec = GpuMatmulSpec {
            format: base.format,
            mode,
        };
        let bytes = weight
            .kernel
            .weight_bytes()
            .ok_or_else(|| shape("projection has no packed weights"))?;
        let input_width = weight.n_in;
        let output_width = weight.n_out;
        runtime.validate(
            bytes,
            spec,
            rows * input_width,
            rows,
            input_width,
            output_width,
            rows * output_width,
        )?;
        let (key, _) = runtime.ensure_weight(bytes, spec, input_width, output_width, None)?;
        Ok(Self {
            bindings: runtime.weights[&key].1,
            spec,
            input_width,
            output_width,
        })
    }
}

fn shape(message: &str) -> VulkanError {
    VulkanError::UnsupportedShape(format!("Qwen4 HC: {message}"))
}

pub(crate) struct HcRuntime {
    runtime: BatchedLinearRuntime,
    rows: usize,
    streams: usize,
    width: usize,
    eps: f32,
    norm: Vec<OperatorBindings>,
    down: Projection,
    up: Projection,
    vocabulary: Projection,
    normalized: ArenaRegion,
    low: ArenaRegion,
    gate: ArenaRegion,
    mixed: ArenaRegion,
    elementwise: usize,
    usable: bool,
}

impl HcRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        context: &'static VulkanContext,
        rows: usize,
        streams: usize,
        width: usize,
        eps: f32,
        gamma: &[f32],
        down: &Weight<'_>,
        up: &Weight<'_>,
        vocabulary: &Weight<'_>,
    ) -> Result<Self, VulkanError> {
        let hc_width = streams.checked_mul(width).ok_or(VulkanError::OutOfMemory)?;
        let rank = down.n_out;
        if rows == 0
            || hc_width == 0
            || rank == 0
            || vocabulary.n_out == 0
            || gamma.len() != hc_width
            || gamma.iter().any(|x| !x.is_finite())
            || !eps.is_finite()
            || eps <= 0.0
            || down.n_in != hc_width
            || up.n_in != rank
            || up.n_out != hc_width
            || vocabulary.n_in != width
        {
            return Err(shape("invalid final-mixer dimensions or norm weights"));
        }
        let [down_spec, up_spec, vocabulary_spec] = [
            GpuMatmulSpec::prepared(down)?,
            GpuMatmulSpec::prepared(up)?,
            GpuMatmulSpec::prepared(vocabulary)?,
        ];
        let fixture_f32 = |spec: GpuMatmulSpec| cfg!(test) && spec.format == GpuWeightFormat::F32;
        if [down_spec, up_spec]
            .iter()
            .any(|&spec| spec.format != GpuWeightFormat::Q8_0 && !fixture_f32(spec))
            || (!matches!(
                vocabulary_spec.format,
                GpuWeightFormat::Q6_K | GpuWeightFormat::Q8_0
            ) && !fixture_f32(vocabulary_spec))
        {
            return Err(shape("native Q8_0 mixers and Q6_K/Q8_0 vocab are required"));
        }
        let checked_rows = |cols| rows.checked_mul(cols).ok_or(VulkanError::OutOfMemory);
        let mut layout = BatchedLinearLayout::new(
            rows,
            hc_width.max(rank),
            hc_width.max(rank).max(vocabulary.n_out),
        )?;
        let normalized = f32_region(&mut layout.size, checked_rows(hc_width)?)?;
        let low = f32_region(&mut layout.size, checked_rows(rank)?)?;
        let gate = f32_region(&mut layout.size, checked_rows(hc_width)?)?;
        let mixed = f32_region(&mut layout.size, checked_rows(width)?)?;
        as_u32((layout.size - 1) / 4, "Qwen4 HC arena word span")?;
        if checked_rows(rank.max(width))?.div_ceil(64)
            > context.limits.max_compute_work_group_count[0] as usize
        {
            return Err(shape("elementwise dispatch exceeds device limits"));
        }
        // Descriptor 0 is the arena, then one per stream's gamma and three projections.
        let capacity = streams.checked_add(4).ok_or(VulkanError::OutOfMemory)?;
        let mut runtime = BatchedLinearRuntime::with_layout(context, layout, capacity)?;
        if runtime.ops.staging.is_some() {
            return Err(shape(
                "single-submit mixer requires a directly mapped arena",
            ));
        }
        for spec in [down_spec, up_spec, vocabulary_spec] {
            match spec.format {
                GpuWeightFormat::Q8_0 => context
                    .validate_q8_0_activation_contract()
                    .map_err(|e| shape(&e))?,
                GpuWeightFormat::Q6_K => context
                    .validate_q8_k_activation_contract()
                    .map_err(|e| shape(&e))?,
                _ => (),
            }
        }
        let mut norm = Vec::with_capacity(streams);
        for stream in gamma.chunks_exact(width) {
            // The shared RMS recorder always reads gamma at word zero.
            let (key, _) = runtime.ensure_weight(
                bytemuck::cast_slice(stream),
                GpuWeightFormat::F32.with_mode(GpuMatmulMode::Dot),
                width,
                1,
                None,
            )?;
            norm.push(runtime.weights[&key].1);
        }
        let elementwise = runtime.ops.add_shader(ELEMENTWISE)?;
        let down = Projection::new(&mut runtime, down, rows)?;
        let up = Projection::new(&mut runtime, up, rows)?;
        let vocabulary = Projection::new(&mut runtime, vocabulary, rows)?;
        Ok(Self {
            runtime,
            rows,
            streams,
            width,
            eps,
            norm,
            down,
            up,
            vocabulary,
            normalized,
            low,
            gate,
            mixed,
            elementwise,
            usable: true,
        })
    }

    pub(crate) fn forward(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), VulkanError> {
        if !self.usable || crate::vulkan::gpu_broken() {
            return Err(shape("device runtime is no longer usable"));
        }
        let hc_width = self.streams * self.width;
        if input.len() != self.rows * hc_width
            || output.len() != self.rows * self.vocabulary.output_width
            || input.iter().any(|x| !x.is_finite())
        {
            return Err(shape("invalid residual or logits buffer"));
        }
        let result = self.submit(input, output);
        if result.is_err() {
            self.usable = false;
        }
        result
    }

    #[cfg(test)]
    pub(crate) fn fail_fence_for_test(&self) {
        self.runtime
            .ops
            .context
            .fail_fence_wait
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn submit(&self, input: &[f32], output: &mut [f32]) -> Result<(), VulkanError> {
        let rt = &self.runtime;
        let op = &rt.ops;
        #[cfg(test)]
        let mut commands = (rt.begin_commands)(op.context)?;
        #[cfg(not(test))]
        let mut commands = super::TokenCommands::begin(op.context)?;
        // The arena is mapped, so uploading while holding the command guard
        // neither submits a transfer nor races a prior uncertain submission.
        op.write_f32(rt.layout.input, input)?;
        let hc_width = self.streams * self.width;
        for (s, &bindings) in self.norm.iter().enumerate() {
            let off = f32_bytes(s * self.width)?;
            let suffix = |region: ArenaRegion| ArenaRegion {
                offset: region.offset + off,
                size: region.size - off,
            };
            op.record_rms_norm_rows(
                &commands,
                bindings,
                suffix(rt.layout.input),
                suffix(self.normalized),
                self.width,
                self.eps,
                self.rows,
                hc_width,
                hc_width,
            )?;
        }
        let project = |projection: &Projection, src, dst| {
            rt.record_projection(
                &commands,
                projection.bindings,
                projection.spec,
                src,
                dst,
                self.rows,
                projection.input_width,
                projection.output_width,
            )
        };
        project(&self.down, self.normalized, self.low)?;
        let words = |region, n| op.f32_word(region, n, "Qwen4 HC elementwise region");
        let streams = as_u32(self.streams, "Qwen4 HC streams")?;
        let rows = as_u32(self.rows, "Qwen4 HC rows")?;
        let n_low = self.rows * self.down.output_width;
        let low_word = words(self.low, n_low)?;
        op.record_custom(
            &commands,
            self.elementwise,
            None,
            &[
                0,
                low_word,
                0,
                low_word,
                as_u32(self.down.output_width, "Qwen4 HC rank")?,
                streams,
                rows,
            ],
            [as_u32(n_low.div_ceil(64), "Qwen4 HC SiLU dispatch")?, 1, 1],
        )?;
        project(&self.up, self.low, self.gate)?;
        let hidden = self.rows * self.width;
        op.record_custom(
            &commands,
            self.elementwise,
            None,
            &[
                1,
                words(self.normalized, self.rows * hc_width)?,
                words(self.gate, self.rows * hc_width)?,
                words(self.mixed, hidden)?,
                as_u32(self.width, "Qwen4 HC width")?,
                streams,
                rows,
            ],
            [as_u32(hidden.div_ceil(64), "Qwen4 HC mix dispatch")?, 1, 1],
        )?;
        let final_output = rt.layout.output_slot(0)?;
        project(&self.vocabulary, self.mixed, final_output)?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        let logits = op.read_f32(final_output, output.len())?;
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(shape("non-finite logits"));
        }
        output.copy_from_slice(logits);
        Ok(())
    }
}

/// One hyper-connection mixer: the per-stream RMS gamma, the low-rank gate
/// and the optional injection projection.
pub(crate) struct MixerWeights {
    norm: Vec<OperatorBindings>,
    down: Projection,
    up: Projection,
    inject: Option<Projection>,
}

/// The weights of one mixer, borrowed from the model.
pub(crate) struct MixerInput<'a> {
    pub(crate) gamma: &'a [f32],
    pub(crate) down: &'a Weight<'a>,
    pub(crate) up: &'a Weight<'a>,
    pub(crate) inject: Option<&'a Weight<'a>>,
}

/// The in-layer hyper-connection state, resident on the device.
///
/// The residual never travels between layers: the mixer reads it, produces
/// the block input and the injection weights, and the combine folds the
/// block output back into it. The host sees the mixed rows (the block
/// input) and the block output, and nothing else.
pub(crate) struct HcLayerRuntime {
    runtime: BatchedLinearRuntime,
    rows: usize,
    streams: usize,
    width: usize,
    eps: f32,
    mixers: Vec<MixerWeights>,
    normalized: ArenaRegion,
    low: ArenaRegion,
    gate: ArenaRegion,
    mixed: ArenaRegion,
    inject_out: ArenaRegion,
    block: ArenaRegion,
    elementwise: usize,
    /// The kernel that splits the reduction axis, when it is opted in.
    split_k: Option<usize>,
    usable: bool,
}

/// The plan of a mixer runtime: its layout and its regions.
///
/// The plan is pure: it needs the shapes but no device, so the chain can
/// lay four runtimes out in one shared arena before any of them is built.
pub(crate) struct HcPlan {
    layout: BatchedLinearLayout,
    normalized: ArenaRegion,
    low: ArenaRegion,
    gate: ArenaRegion,
    mixed: ArenaRegion,
    inject_out: ArenaRegion,
    block: ArenaRegion,
    capacity: usize,
}

impl HcPlan {
    /// The bytes this runtime takes in the arena.
    pub(crate) fn size(&self) -> usize {
        self.layout.size
    }
}

impl HcLayerRuntime {
    /// Build the runtime for `mixers` mixers over a residual of
    /// `[rows, streams, width]`.
    pub(crate) fn new(
        context: &'static VulkanContext,
        rows: usize,
        streams: usize,
        width: usize,
        eps: f32,
        mixers: &[MixerInput<'_>],
    ) -> Result<Self, VulkanError> {
        let plan = Self::plan(context, 0, rows, streams, width, eps, mixers)?;
        Self::build(context, plan, rows, streams, width, eps, mixers, None)
    }

    /// The layout and the regions of a mixer runtime, starting at `base`
    /// bytes into the arena.
    pub(crate) fn plan(
        context: &'static VulkanContext,
        base: usize,
        rows: usize,
        streams: usize,
        width: usize,
        eps: f32,
        mixers: &[MixerInput<'_>],
    ) -> Result<HcPlan, VulkanError> {
        let hc_width = streams.checked_mul(width).ok_or(VulkanError::OutOfMemory)?;
        let first = mixers
            .first()
            .ok_or_else(|| shape("no hyper-connection mixer to build"))?;
        let rank = first.down.n_out;
        if rows == 0
            || hc_width == 0
            || rank == 0
            || !eps.is_finite()
            || eps <= 0.0
            || first.down.n_in != hc_width
            || first.up.n_in != rank
            || first.up.n_out != hc_width
        {
            return Err(shape("invalid hyper-connection mixer dimensions"));
        }
        for mixer in mixers {
            if mixer.gamma.len() != hc_width
                || mixer.gamma.iter().any(|x| !x.is_finite())
                || mixer.down.n_in != hc_width
                || mixer.down.n_out != rank
                || mixer.up.n_in != rank
                || mixer.up.n_out != hc_width
            {
                return Err(shape("hyper-connection mixer dimensions do not agree"));
            }
            if let Some(inject) = mixer.inject {
                if inject.n_in != hc_width || inject.n_out != streams {
                    return Err(shape("invalid hyper-connection injection projection"));
                }
            }
            for weight in [Some(mixer.down), Some(mixer.up), mixer.inject]
                .into_iter()
                .flatten()
            {
                let spec = GpuMatmulSpec::prepared(weight)?;
                if spec.format != GpuWeightFormat::Q8_0 {
                    return Err(shape("native Q8_0 hyper-connection mixers are required"));
                }
            }
        }
        let checked_rows = |cols| rows.checked_mul(cols).ok_or(VulkanError::OutOfMemory);
        let mut layout = BatchedLinearLayout::with_output_slots_at(
            base,
            rows,
            hc_width.max(rank),
            hc_width.max(rank).max(streams),
            1,
        )?;
        let normalized = f32_region(&mut layout.size, checked_rows(hc_width)?)?;
        let low = f32_region(&mut layout.size, checked_rows(rank)?)?;
        let gate = f32_region(&mut layout.size, checked_rows(hc_width)?)?;
        let mixed = f32_region(&mut layout.size, checked_rows(width)?)?;
        let inject_out = f32_region(&mut layout.size, checked_rows(streams)?)?;
        let block = f32_region(&mut layout.size, checked_rows(width)?)?;
        as_u32((layout.size - 1) / 4, "Qwen4 HC layer arena word span")?;
        if checked_rows(rank.max(width))?.div_ceil(64)
            > context.limits.max_compute_work_group_count[0] as usize
        {
            return Err(shape("elementwise dispatch exceeds device limits"));
        }
        // One descriptor per stream gamma and per projection of every mixer.
        let capacity = mixers
            .len()
            .checked_mul(streams + 3)
            .and_then(|slots| slots.checked_add(1))
            .ok_or(VulkanError::OutOfMemory)?;
        Ok(HcPlan {
            layout,
            normalized,
            low,
            gate,
            mixed,
            inject_out,
            block,
            capacity,
        })
    }

    /// Build the runtime of a mixer layer stack.
    ///
    /// `arena` is the shared buffer when the chain gives one: the four
    /// runtimes of the chain then hand regions to each other instead of
    /// copying them.
    pub(crate) fn build(
        context: &'static VulkanContext,
        plan: HcPlan,
        rows: usize,
        streams: usize,
        width: usize,
        eps: f32,
        mixers: &[MixerInput<'_>],
        arena: Option<GpuBuffer>,
    ) -> Result<Self, VulkanError> {
        let HcPlan {
            layout,
            normalized,
            low,
            gate,
            mixed,
            inject_out,
            block,
            capacity,
        } = plan;
        let mut runtime = match arena {
            Some(arena) => BatchedLinearRuntime::with_layout_in(context, layout, capacity, arena)?,
            None => BatchedLinearRuntime::with_layout(context, layout, capacity)?,
        };
        if runtime.ops.staging.is_some() {
            return Err(shape(
                "single-submit mixer requires a directly mapped arena",
            ));
        }
        context
            .validate_q8_0_activation_contract()
            .map_err(|e| shape(&e))?;
        let elementwise = runtime.ops.add_shader(ELEMENTWISE)?;
        let split_k = if split_k_enabled() {
            Some(runtime.ops.add_shader(SPLIT_K)?)
        } else {
            None
        };
        let mut built = Vec::with_capacity(mixers.len());
        for mixer in mixers {
            let mut norm = Vec::with_capacity(streams);
            for stream in mixer.gamma.chunks_exact(width) {
                let (key, _) = runtime.ensure_weight(
                    bytemuck::cast_slice(stream),
                    GpuWeightFormat::F32.with_mode(GpuMatmulMode::Dot),
                    width,
                    1,
                    None,
                )?;
                norm.push(runtime.weights[&key].1);
            }
            let inject = match mixer.inject {
                Some(weight) => Some(Projection::with_mode(
                    &mut runtime,
                    weight,
                    rows,
                    GpuMatmulMode::PreQuantized,
                )?),
                None => None,
            };
            built.push(MixerWeights {
                norm,
                // The low-rank projection reads the activation the mixer
                // quantized, so it runs in the pre-quantized mode and skips
                // a quantization that would produce the same bytes.
                down: Projection::with_mode(
                    &mut runtime,
                    mixer.down,
                    rows,
                    GpuMatmulMode::PreQuantized,
                )?,
                up: Projection::new(&mut runtime, mixer.up, rows)?,
                inject,
            });
        }
        Ok(Self {
            runtime,
            rows,
            streams,
            width,
            eps,
            mixers: built,
            normalized,
            low,
            gate,
            mixed,
            inject_out,
            block,
            elementwise,
            split_k,
            usable: true,
        })
    }

    /// The number of mixers this runtime holds.
    pub(crate) fn mixers(&self) -> usize {
        self.mixers.len()
    }

    /// The mixed block input, as the device sees it.
    ///
    /// The chain hands this region to the attention and expert runtimes,
    /// which own their own arenas.
    pub(crate) fn mixed_region(&self) -> ArenaRegion {
        self.mixed
    }

    /// The block output the host hands to the device.
    pub(crate) fn block_region(&self) -> ArenaRegion {
        self.block
    }

    /// The arena this runtime records into.
    pub(crate) fn arena(&self) -> &super::Qwen3Ops<'_> {
        self.runtime.ops()
    }

    /// The width of one residual stream.
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Time the stages of one mix on their own: the residual normalisation,
    /// the low-rank projection, the gate projection and the injection
    /// projection.
    ///
    /// A single row cannot fill the device, so the stage that reads the
    /// weights with the fewest workgroups is the one that decides whether
    /// the layer mixer belongs on the device at all.
    #[cfg(test)]
    pub(crate) fn probe_stages(&mut self, rows: usize, mixer: usize) -> Vec<(&'static str, f64)> {
        let rt = &self.runtime;
        let op = &rt.ops;
        let weights = &self.mixers[mixer];
        let hc_width = self.streams * self.width;
        let rounds = 50;
        let mut out = Vec::new();

        let time = |label: &'static str, record: &mut dyn FnMut(&super::TokenCommands<'_>)| {
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                let commands = super::TokenCommands::begin(op.context).unwrap();
                record(&commands);
                commands.submit_and_wait().unwrap();
            }
            (label, start.elapsed().as_secs_f64() / rounds as f64)
        };

        // The grouped normalisation, one dispatch per stream.
        out.push(time("norm", &mut |commands| {
            for (stream, &bindings) in weights.norm.iter().enumerate() {
                let off = f32_bytes(stream * self.width).unwrap();
                let suffix = |region: ArenaRegion| ArenaRegion {
                    offset: region.offset + off,
                    size: region.size - off,
                };
                op.record_rms_norm_rows(
                    commands,
                    bindings,
                    suffix(rt.layout.input),
                    suffix(self.normalized),
                    self.width,
                    self.eps,
                    rows,
                    hc_width,
                    hc_width,
                )
                .unwrap();
            }
        }));
        // The low-rank projection: [streams * width] -> [rank]. The
        // projection reads the activation the mixer quantized, so the
        // quantization is part of the stage.
        out.push(time("down", &mut |commands| {
            op.record_q8_quantization(
                commands,
                self.normalized,
                rt.layout.q8,
                rt.layout.scales,
                rt.layout.sums,
                hc_width,
                rows,
                hc_width,
            )
            .unwrap();
            rt.record_projection(
                commands,
                weights.down.bindings,
                weights.down.spec,
                self.normalized,
                self.low,
                rows,
                weights.down.input_width,
                weights.down.output_width,
            )
            .unwrap();
        }));
        // The gate projection: [rank] -> [streams * width].
        out.push(time("up", &mut |commands| {
            rt.record_projection(
                commands,
                weights.up.bindings,
                weights.up.spec,
                self.low,
                self.gate,
                rows,
                weights.up.input_width,
                weights.up.output_width,
            )
            .unwrap();
        }));
        // The injection projection: [streams * width] -> [streams].
        out.push(time("inject", &mut |commands| {
            let inject = weights.inject.as_ref().unwrap();
            rt.record_projection(
                commands,
                inject.bindings,
                inject.spec,
                self.normalized,
                self.inject_out,
                rows,
                inject.input_width,
                inject.output_width,
            )
            .unwrap();
        }));
        out
    }

    /// Seed the residual with the token embedding, replicated per stream.
    ///
    /// The arena is mapped, so this is a host write into device memory: the
    /// residual is uploaded once per forward and never again.
    pub(crate) fn init_res(&mut self, rows: usize, embedding: &[f32]) -> Result<(), VulkanError> {
        if !self.usable || crate::vulkan::gpu_broken() {
            return Err(shape("device runtime is no longer usable"));
        }
        let hc_width = self.streams * self.width;
        if rows > self.rows || embedding.len() != rows * self.width {
            return Err(shape("invalid residual seed"));
        }
        let region = self.runtime.layout.input;
        let mut residual = vec![0.0f32; rows * hc_width];
        for row in 0..rows {
            for stream in 0..self.streams {
                let start = (row * self.streams + stream) * self.width;
                residual[start..start + self.width]
                    .copy_from_slice(&embedding[row * self.width..(row + 1) * self.width]);
            }
        }
        self.runtime.ops.write_f32(region, &residual)?;
        Ok(())
    }

    /// Read the residual back, for the paths that need it on the host.
    pub(crate) fn read_res(&mut self, rows: usize) -> Result<Vec<f32>, VulkanError> {
        if rows > self.rows {
            return Err(shape("residual read exceeds the runtime"));
        }
        let region = self.runtime.layout.input;
        let count = rows * self.streams * self.width;
        Ok(self.runtime.ops.read_f32(region, count)?.to_vec())
    }

    /// Write the residual back, for the paths that own it on the host.
    ///
    /// The host buffer may be longer than this chunk: only the rows of the
    /// chunk are written.
    pub(crate) fn write_res(&mut self, rows: usize, residual: &[f32]) -> Result<(), VulkanError> {
        let count = rows * self.streams * self.width;
        if rows > self.rows || residual.len() < count {
            return Err(shape("residual write does not match the runtime"));
        }
        let region = self.runtime.layout.input;
        self.runtime.ops.write_f32(region, &residual[..count])?;
        Ok(())
    }

    /// Mix the residual into the block input of mixer `mixer`.
    ///
    /// Returns the mixed rows. The injection weights stay on the device:
    /// the combine that consumes them runs there too.
    pub(crate) fn mix(&mut self, rows: usize, mixer: usize) -> Result<Vec<f32>, VulkanError> {
        if !self.usable || crate::vulkan::gpu_broken() {
            return Err(shape("device runtime is no longer usable"));
        }
        if rows == 0 || rows > self.rows || mixer >= self.mixers.len() {
            return Err(shape("invalid mixer request"));
        }
        let result = self.submit_mix(rows, mixer);
        if result.is_err() {
            self.usable = false;
        }
        result
    }

    /// Fold the block output into the residual and mix the next block input.
    ///
    /// The combine and the mix that follows it are one submission: the
    /// device would otherwise pay a fence wait for each of them, and on a
    /// shared-memory device that wait is longer than the work.
    pub(crate) fn combine_and_mix(
        &mut self,
        rows: usize,
        block: &[f32],
        mixer: usize,
    ) -> Result<Vec<f32>, VulkanError> {
        if !self.usable || crate::vulkan::gpu_broken() {
            return Err(shape("device runtime is no longer usable"));
        }
        if rows == 0
            || rows > self.rows
            || mixer >= self.mixers.len()
            || block.len() != rows * self.width
        {
            return Err(shape("invalid block output"));
        }
        let result = self.submit_combine_and_mix(rows, block, mixer);
        if result.is_err() {
            self.usable = false;
        }
        result
    }

    /// Fold the block output back into the residual.
    pub(crate) fn combine(&mut self, rows: usize, block: &[f32]) -> Result<(), VulkanError> {
        if !self.usable || crate::vulkan::gpu_broken() {
            return Err(shape("device runtime is no longer usable"));
        }
        if rows == 0 || rows > self.rows || block.len() != rows * self.width {
            return Err(shape("invalid block output"));
        }
        let result = self.submit_combine(rows, block);
        if result.is_err() {
            self.usable = false;
        }
        result
    }

    fn submit_mix(&self, rows: usize, mixer: usize) -> Result<Vec<f32>, VulkanError> {
        let rt = &self.runtime;
        let op = &rt.ops;
        let mut commands = super::TokenCommands::begin(op.context)?;
        self.record_mix(&commands, rows, mixer)?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        let hidden = rows * self.width;
        let mixed = op.read_f32(self.mixed, hidden)?;
        if mixed.iter().any(|x| !x.is_finite()) {
            return Err(shape("non-finite mixed row"));
        }
        Ok(mixed.to_vec())
    }

    fn submit_combine_and_mix(
        &self,
        rows: usize,
        block: &[f32],
        mixer: usize,
    ) -> Result<Vec<f32>, VulkanError> {
        let rt = &self.runtime;
        let op = &rt.ops;
        let mut commands = super::TokenCommands::begin(op.context)?;
        // The arena is mapped, so this is a host copy into device memory.
        op.write_f32(self.block, block)?;
        self.record_combine(&commands, rows)?;
        self.record_mix(&commands, rows, mixer)?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        let hidden = rows * self.width;
        let mixed = op.read_f32(self.mixed, hidden)?;
        if mixed.iter().any(|x| !x.is_finite()) {
            return Err(shape("non-finite mixed row"));
        }
        Ok(mixed.to_vec())
    }

    fn submit_combine(&self, rows: usize, block: &[f32]) -> Result<(), VulkanError> {
        let rt = &self.runtime;
        let op = &rt.ops;
        let commands = super::TokenCommands::begin(op.context)?;
        // The arena is mapped, so this is a host copy into device memory.
        op.write_f32(self.block, block)?;
        self.record_combine(&commands, rows)?;
        commands.submit_and_wait()?;
        Ok(())
    }

    /// Record the fold of the block output into the residual.
    pub(crate) fn record_combine(
        &self,
        commands: &super::TokenCommands<'_>,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let rt = &self.runtime;
        let op = &rt.ops;
        let hidden = rows * self.width;
        let words = |region, n| op.f32_word(region, n, "Qwen4 HC elementwise region");
        op.record_custom(
            commands,
            self.elementwise,
            None,
            &[
                2,
                words(rt.layout.input, rows * self.streams * self.width)?,
                words(self.block, hidden)?,
                words(self.inject_out, rows * self.streams)?,
                as_u32(self.width, "Qwen4 HC width")?,
                as_u32(self.streams, "Qwen4 HC streams")?,
                as_u32(rows, "Qwen4 HC rows")?,
            ],
            [
                as_u32(hidden.div_ceil(64), "Qwen4 HC combine dispatch")?,
                1,
                1,
            ],
        )?;
        Ok(())
    }

    /// Record the quantization of an activation and the projection that
    /// reads it with the reduction axis split across the lanes.
    ///
    /// The generic matmul gives one output row to one invocation, so a
    /// projection with few outputs leaves the device idle: the low-rank
    /// projection of the mixer produces 256 outputs and reads 2 MB of
    /// weights, which is a handful of workgroups. This kernel gives the
    /// reduction axis of a row to the lanes of a workgroup, and the lanes
    /// add their partial sums in a fixed tree.
    fn record_split_projection(
        &self,
        commands: &super::TokenCommands<'_>,
        pipeline: usize,
        projection: &Projection,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let rt = &self.runtime;
        let op = &rt.ops;
        let n_in = projection.input_width;
        let n_out = projection.output_width;
        let blocks = n_in / 32;
        // The activation is quantized the way the generic path quantizes it,
        // so the numbers the projection reads do not change.
        let (quantize, push, dispatch) = op.block_q8_quantization(
            projection.spec.mode,
            input,
            rt.layout.q8,
            rt.layout.scales,
            rt.layout.sums,
            n_in,
            rows,
            n_in,
        )?;
        op.record_linear_dispatch(commands, quantize, op.arena_bindings, &push, dispatch);
        // A row with fewer blocks than lanes gives the spare lanes to the
        // neighbouring rows, so a workgroup still covers 64 rows of work.
        let lanes_per_row = blocks.clamp(1, 64);
        let rows_per_group = 64 / lanes_per_row;
        let arena_size = rt.layout.size as usize;
        let scale_bytes = f32_bytes(n_in / 32)?;
        let mut push = [0u32; 12];
        push[0] = row_word(
            arena_size,
            rt.layout.q8,
            rows,
            n_in,
            n_in,
            "Qwen4 HC Q8 activation",
        )?;
        push[1] = row_word(
            arena_size,
            rt.layout.scales,
            rows,
            scale_bytes,
            scale_bytes,
            "Qwen4 HC activation scales",
        )?;
        push[2] = as_u32(n_in, "Qwen4 HC width")?;
        push[3] = as_u32(blocks, "Qwen4 HC blocks")?;
        push[4] = row_word(
            arena_size,
            output,
            rows,
            f32_bytes(n_out)?,
            f32_bytes(n_out)?,
            "Qwen4 HC projection output",
        )?;
        push[5] = as_u32(n_out, "Qwen4 HC output rows")?;
        push[6] = as_u32(n_out, "Qwen4 HC output stride")?;
        push[7] = as_u32(rows, "Qwen4 HC token rows")?;
        push[8] = as_u32(n_in / 4, "Qwen4 HC Q8 stride")?;
        push[9] = as_u32(n_in / 32, "Qwen4 HC scale stride")?;
        push[10] = as_u32(rows_per_group, "Qwen4 HC rows per group")?;
        push[11] = q8_dot_mode();
        let groups = n_out.div_ceil(rows_per_group);
        op.record_custom(
            commands,
            pipeline,
            Some(projection.bindings),
            &push,
            [
                as_u32(groups, "Qwen4 HC split-K dispatch")?,
                1,
                as_u32(rows, "Qwen4 HC split-K rows")?,
            ],
        )?;
        Ok(())
    }

    /// Record one mixer projection, on the kernel the session asked for.
    fn record_projection(
        &self,
        commands: &super::TokenCommands<'_>,
        projection: &Projection,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
    ) -> Result<(), VulkanError> {
        match self.split_k {
            Some(pipeline) => {
                self.record_split_projection(commands, pipeline, projection, input, output, rows)
            }
            None => {
                let rt = &self.runtime;
                rt.record_projection(
                    commands,
                    projection.bindings,
                    projection.spec,
                    input,
                    output,
                    rows,
                    projection.input_width,
                    projection.output_width,
                )
            }
        }
    }

    /// Record the mix of the residual into a block input.
    pub(crate) fn record_mix(
        &self,
        commands: &super::TokenCommands<'_>,
        rows: usize,
        mixer: usize,
    ) -> Result<(), VulkanError> {
        let rt = &self.runtime;
        let op = &rt.ops;
        let weights = &self.mixers[mixer];
        let hc_width = self.streams * self.width;
        // The four streams are disjoint regions, so their normalisations do
        // not wait for each other: only the last one carries the barrier
        // the projection below needs.
        let last = weights.norm.len().saturating_sub(1);
        for (stream, &bindings) in weights.norm.iter().enumerate() {
            let off = f32_bytes(stream * self.width)?;
            let suffix = |region: ArenaRegion| ArenaRegion {
                offset: region.offset + off,
                size: region.size - off,
            };
            if stream == last {
                op.record_rms_norm_rows(
                    commands,
                    bindings,
                    suffix(rt.layout.input),
                    suffix(self.normalized),
                    self.width,
                    self.eps,
                    rows,
                    hc_width,
                    hc_width,
                )?;
            } else {
                op.record_rms_norm_rows_deferred(
                    commands,
                    bindings,
                    suffix(rt.layout.input),
                    suffix(self.normalized),
                    self.width,
                    self.eps,
                    rows,
                    hc_width,
                    hc_width,
                )?;
            }
        }
        commands.mark("hc.norms");
        // The low-rank projection and the injection projection read the same
        // activation, so the activation is quantized once and both read
        // those bytes. The injection's dispatch is recorded first and does
        // not close with a barrier: the low-rank dispatch that follows
        // reads the same bytes and writes another region, so the two run
        // next to each other instead of one after the other.
        //
        // The split kernel quantizes the activation itself, so there the
        // low-rank projection has to come first.
        let overlap = self.split_k.is_none();
        if overlap {
            op.record_q8_quantization(
                commands,
                self.normalized,
                rt.layout.q8,
                rt.layout.scales,
                rt.layout.sums,
                hc_width,
                rows,
                hc_width,
            )?;
            if let Some(inject) = &weights.inject {
                rt.record_projection_deferred(
                    commands,
                    inject.bindings,
                    inject.spec,
                    self.normalized,
                    self.inject_out,
                    rows,
                    inject.input_width,
                    inject.output_width,
                )?;
            }
        }
        self.record_projection(commands, &weights.down, self.normalized, self.low, rows)?;
        commands.mark("hc.lowrank");
        let words = |region, n| op.f32_word(region, n, "Qwen4 HC elementwise region");
        let streams = as_u32(self.streams, "Qwen4 HC streams")?;
        let rows_u = as_u32(rows, "Qwen4 HC rows")?;
        let n_low = rows * weights.down.output_width;
        let low_word = words(self.low, n_low)?;
        op.record_custom(
            commands,
            self.elementwise,
            None,
            &[
                0,
                low_word,
                0,
                low_word,
                as_u32(weights.down.output_width, "Qwen4 HC rank")?,
                streams,
                rows_u,
            ],
            [as_u32(n_low.div_ceil(64), "Qwen4 HC SiLU dispatch")?, 1, 1],
        )?;
        commands.mark("hc.silu");
        // The split kernel quantizes the activation itself, so there the
        // injection projection comes after the low-rank projection: it
        // reads the bytes that projection quantized, before the gate
        // projection quantizes its own input over the shared activation
        // region.
        if !overlap {
            if let Some(inject) = &weights.inject {
                rt.record_projection(
                    commands,
                    inject.bindings,
                    inject.spec,
                    self.normalized,
                    self.inject_out,
                    rows,
                    inject.input_width,
                    inject.output_width,
                )?;
            }
        }
        self.record_projection(commands, &weights.up, self.low, self.gate, rows)?;
        commands.mark("hc.gate");
        let hidden = rows * self.width;
        op.record_custom(
            commands,
            self.elementwise,
            None,
            &[
                1,
                words(self.normalized, rows * hc_width)?,
                words(self.gate, rows * hc_width)?,
                words(self.mixed, hidden)?,
                as_u32(self.width, "Qwen4 HC width")?,
                streams,
                rows_u,
            ],
            [as_u32(hidden.div_ceil(64), "Qwen4 HC mix dispatch")?, 1, 1],
        )?;
        commands.mark("hc.mix");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ComputePolicy;
    use crate::core::loader::GGUFLoader;
    use crate::core::tensor::{load_f32_tensor_flat, load_weight_any, GGMLType};
    use crate::core::thread_pool::ComputePool;
    use crate::ops::kernel::{PreparedRows, QuantizedTensor};
    use crate::ops::{quant::BlockQ8K, rms_norm_inplace, silu_inplace};
    use std::sync::atomic::Ordering;

    const EPS: f32 = 1e-6;

    fn context() -> &'static VulkanContext {
        ComputePolicy::Auto
            .context()
            .unwrap()
            .expect("requires Vulkan device")
    }

    struct CpuOutput {
        normalized: Vec<f32>,
        low: Vec<f32>,
        gate: Vec<f32>,
        mixed: Vec<f32>,
        logits: Vec<f32>,
    }

    fn cpu_reference(
        input: &[f32],
        gamma: &[f32],
        down: &Weight<'_>,
        up: &Weight<'_>,
        vocabulary: &Weight<'_>,
    ) -> CpuOutput {
        let _cpu = ComputePolicy::Cpu.cpu_scope();
        let width = vocabulary.n_in;
        let hc_width = gamma.len();
        let streams = hc_width / width;
        let rows = input.len() / hc_width;
        let rank = down.n_out;
        let pool = ComputePool::new(4);
        let mut normalized = input.to_vec();
        for row in normalized.chunks_exact_mut(hc_width) {
            for (stream, weights) in row.chunks_exact_mut(width).zip(gamma.chunks_exact(width)) {
                rms_norm_inplace(stream, weights, EPS);
            }
        }
        // Qwen4 uses shared PreparedRows for HC down and the normal Weight::matmul
        // entrypoint for up. Do not replace the Q8 operators with dequantized F32.
        let mut prepared = PreparedRows::new(rows, hc_width);
        prepared
            .prepare(
                &normalized,
                rows,
                hc_width,
                down.needs_q8_0_activation(),
                down.uses_q8_k(),
            )
            .unwrap();
        let mut low = vec![0.; rows * rank];
        prepared.matmul(down, &normalized, &mut low, &pool).unwrap();
        let mut gate = Vec::new();
        for row in low.chunks_exact_mut(rank) {
            for x in row.iter_mut() {
                *x /= streams as f32;
            }
            silu_inplace(row);
            gate.extend(up.matmul(row));
        }
        let mut mixed = vec![0.; rows * width];
        for row in 0..rows {
            for column in 0..width {
                let mut sum = 0.;
                for stream in 0..streams {
                    let i = row * hc_width + stream * width + column;
                    sum += normalized[i] * (1. / (1. + (-gate[i]).exp()));
                }
                mixed[row * width + column] = sum / streams as f32;
            }
        }
        let mut logits = vec![0.; rows * vocabulary.n_out];
        let mut blocks = vec![
            BlockQ8K {
                d: 0.,
                qs: [0; 256],
                bsums: [0; 16]
            };
            width.div_ceil(256)
        ];
        let mut q8 = vec![0; width];
        let mut scales = vec![0.; width.div_ceil(32)];
        for (row, result) in mixed
            .chunks_exact(width)
            .zip(logits.chunks_exact_mut(vocabulary.n_out))
        {
            vocabulary.quantize_and_matmul_with_scratch(
                row,
                &mut blocks,
                &mut q8,
                &mut scales,
                result,
                &pool,
            );
        }
        CpuOutput {
            normalized,
            low,
            gate,
            mixed,
            logits,
        }
    }

    fn error(reference: &[f32], device: &[f32]) -> (f64, f64) {
        assert_eq!(reference.len(), device.len());
        let (mut sum, mut norm, mut max) = (0_f64, 0_f64, 0_f64);
        for (&a, &b) in reference.iter().zip(device) {
            assert!(a.is_finite() && b.is_finite());
            let d = f64::from(a) - f64::from(b);
            sum += d * d;
            norm += f64::from(a).powi(2);
            max = max.max(d.abs());
        }
        (max, if sum == 0.0 { 0.0 } else { (sum / norm).sqrt() })
    }

    fn asymmetric(rows: usize, streams: usize, width: usize, phase: f32) -> Vec<f32> {
        (0..rows * streams * width)
            .map(|i| {
                let stream = (i / width) % streams;
                let row = i / (width * streams);
                let t = i as f32;
                let amplitude = (0.11 + stream as f32 * 0.31) / (1. + row as f32);
                amplitude * ((0.071 * t + phase).sin() + 0.35 * (0.0241 * t - phase).cos())
            })
            .collect()
    }

    fn f32_weight(input: usize, output: usize, phase: f32) -> Weight<'static> {
        let data = (0..input * output)
            .map(|i| {
                let t = i as f32;
                (0.73 * t + phase).sin() * (2.1 / (input as f32).sqrt())
            })
            .collect();
        Weight::from_quantized(QuantizedTensor::F32 {
            data,
            n_in: input,
            n_out: output,
        })
    }

    #[test]
    #[ignore = "requires an actual Vulkan device with directly mapped arena"]
    fn qwen4_final_hc_asymmetric_stages_and_atomic_failure() {
        let context = context();
        let (rows, streams, width, rank, vocab) = (3, 3, 64, 32, 37);
        let hw = streams * width;
        let gamma: Vec<_> = (0..hw).map(|i| 0.7 + (i % 17) as f32 * 0.033).collect();
        let down = f32_weight(hw, rank, 0.2);
        let up = f32_weight(rank, hw, 0.5);
        let output = f32_weight(width, vocab, 1.2);
        let mut runtime = HcRuntime::new(
            context, rows, streams, width, EPS, &gamma, &down, &up, &output,
        )
        .unwrap();
        let mut input = asymmetric(rows, streams, width, 0.0);
        // Check near-epsilon (first stream) and the exact zero-row case too.
        input[..width].fill(5e-6);
        input[2 * hw..].fill(0.0);
        let expected = cpu_reference(&input, &gamma, &down, &up, &output);
        let mut result = vec![-888.; rows * vocab];
        let warm = context.compute_stats();
        runtime.forward(&input, &mut result).unwrap();
        assert_eq!(context.compute_stats().since(warm).submissions, 1);
        assert!(result[2 * vocab..].iter().all(|x| *x == 0.0));
        let op = &runtime.runtime.ops;
        for (label, region, expected) in [
            ("RMS", runtime.normalized, &expected.normalized),
            ("SiLU", runtime.low, &expected.low),
            ("gate", runtime.gate, &expected.gate),
            ("mix", runtime.mixed, &expected.mixed),
        ] {
            let observed = op.read_f32(region, expected.len()).unwrap();
            let (max, relative) = error(expected, observed);
            assert!(max < 1e-4 && relative < 1e-4, "{label}: {max}, {relative}");
        }
        let (max, relative) = error(&expected.logits, &result);
        assert!(max < 1e-4 && relative < 1e-4, "logits: {max}, {relative}");
        let saved = result.clone();
        let before = context.compute_stats();
        input[0] = f32::NAN;
        assert!(runtime.forward(&input, &mut result).is_err());
        assert_eq!(result, saved);
        assert_eq!(context.compute_stats().since(before).submissions, 0);
        input[0] = 0.5;
        // This hook reports Timeout after actual queue dispatch and fence wait.
        context.fail_fence_wait.store(true, Ordering::Relaxed);
        assert!(matches!(
            runtime.forward(&input, &mut result),
            Err(VulkanError::Timeout)
        ));
        assert_eq!(context.compute_stats().since(before).submissions, 1);
        assert_eq!(result, saved);
        assert!(runtime.forward(&input, &mut result).is_err());
        assert_eq!(context.compute_stats().since(before).submissions, 1);
    }

    fn q8_fixture(n_in: usize, n_out: usize, lane: usize) -> Vec<u8> {
        assert_eq!(n_in % 32, 0);
        let mut packed = Vec::with_capacity(n_out * n_in / 32 * 34);
        for row in 0..n_out {
            for block in 0..n_in / 32 {
                let scale = [0x1800u16, 0x1c00, 0x2000, 0x2400][(row + block + lane) % 4];
                packed.extend_from_slice(&scale.to_le_bytes());
                for i in 0..32 {
                    let code = (13 * row + 7 * block + 17 * i + 3 * row * block + 5 * lane) % 41;
                    packed.push((code as i8 - 20) as u8);
                }
            }
        }
        packed
    }

    /// The host reference for one layer mixer: the grouped RMS over the
    /// streams, the low-rank gate, the mix and the injection weights.
    fn cpu_layer_mix(
        residual: &[f32],
        gamma: &[f32],
        down: &Weight<'_>,
        up: &Weight<'_>,
        inject: &Weight<'_>,
        streams: usize,
        width: usize,
        rows: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let hc_width = streams * width;
        let rank = down.n_out;
        let pool = ComputePool::new(4);
        let mut normalized = residual.to_vec();
        for row in normalized.chunks_exact_mut(hc_width) {
            for (stream, weights) in row.chunks_exact_mut(width).zip(gamma.chunks_exact(width)) {
                rms_norm_inplace(stream, weights, EPS);
            }
        }
        let mut prepared = PreparedRows::new(rows, hc_width);
        prepared
            .prepare(
                &normalized,
                rows,
                hc_width,
                down.needs_q8_0_activation(),
                down.uses_q8_k(),
            )
            .unwrap();
        let mut low = vec![0.0f32; rows * rank];
        prepared.matmul(down, &normalized, &mut low, &pool).unwrap();
        let mut mixed = vec![0.0f32; rows * width];
        let mut weights = vec![0.0f32; rows * streams];
        for row in 0..rows {
            let mut lo = low[row * rank..(row + 1) * rank].to_vec();
            for value in lo.iter_mut() {
                *value /= streams as f32;
            }
            silu_inplace(&mut lo);
            let gate = up.matmul(&lo);
            for stream in 0..streams {
                for column in 0..width {
                    let sigmoid = 1.0 / (1.0 + (-gate[stream * width + column]).exp());
                    mixed[row * width + column] +=
                        normalized[(row * streams + stream) * width + column] * sigmoid;
                }
            }
            for value in mixed[row * width..(row + 1) * width].iter_mut() {
                *value /= streams as f32;
            }
            let extra = inject.matmul(&normalized[row * hc_width..(row + 1) * hc_width]);
            for stream in 0..streams {
                weights[row * streams + stream] = extra[stream] / streams as f32;
            }
        }
        (mixed, weights)
    }

    /// The in-layer mixer has to agree with the host: the mixed rows, the
    /// injection weights and the fold of the block output.
    ///
    /// One row and several rows take different kernels -- a single row
    /// reads the quantized activation with the per-row matmul, several
    /// rows share the weight with the tiled one -- so both are checked.
    #[test]
    #[ignore = "requires actual Vulkan hardware"]
    fn qwen4_hc_layer_mix_and_combine_match_the_host() {
        for rows in [1usize, 3] {
            layer_mix_matches_the_host(rows);
        }
    }

    /// The shared arena must not change the numbers.
    ///
    /// The chain gives its four runtimes one arena, and each of them takes
    /// a slice of it: the regions are then absolute, and a runtime that
    /// starts at an offset has to read and write the same bytes as one
    /// that starts at zero.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn layer_mix_in_a_shared_arena_matches_the_own_arena() {
        let context = context();
        let rows = 2usize;
        let (streams, width, rank) = (4usize, 64usize, 32usize);
        let hw = streams * width;
        let gamma: Vec<_> = (0..hw).map(|i| 0.7 + (i % 17) as f32 * 0.033).collect();
        let d = q8_fixture(hw, rank, 0);
        let u = q8_fixture(rank, hw, 1);
        let inj = q8_fixture(hw, streams, 2);
        let weight = |bytes, n_in, n_out| {
            Weight::from_quantized(QuantizedTensor::from_bytes(
                bytes,
                GGMLType::Q8_0,
                n_in,
                n_out,
            ))
        };
        let down = weight(&d, hw, rank);
        let up = weight(&u, rank, hw);
        let inject = weight(&inj, hw, streams);
        let mixers = vec![MixerInput {
            gamma: &gamma,
            down: &down,
            up: &up,
            inject: Some(&inject),
        }];
        let mut own = HcLayerRuntime::new(context, rows, streams, width, EPS, &mixers).unwrap();
        // The same runtime, in a shared arena, at an offset.
        let plan = HcLayerRuntime::plan(context, 4096, rows, streams, width, EPS, &mixers).unwrap();
        let (arena, _staging) =
            unsafe { context.allocate_operator_arena(plan.size(), false).unwrap() };
        let mut shared = HcLayerRuntime::build(
            context,
            plan,
            rows,
            streams,
            width,
            EPS,
            &mixers,
            Some(arena),
        )
        .unwrap();
        let embedding: Vec<f32> = (0..rows * width).map(|i| (0.31 * i as f32).sin()).collect();
        own.init_res(rows, &embedding).unwrap();
        shared.init_res(rows, &embedding).unwrap();
        assert_eq!(own.read_res(rows).unwrap(), shared.read_res(rows).unwrap());
        assert_eq!(own.mix(rows, 0).unwrap(), shared.mix(rows, 0).unwrap());
    }

    fn layer_mix_matches_the_host(rows: usize) {
        let context = context();
        let (streams, width, rank) = (4, 64, 32);
        let hw = streams * width;
        let gamma: Vec<_> = (0..hw).map(|i| 0.7 + (i % 17) as f32 * 0.033).collect();
        let d = q8_fixture(hw, rank, 0);
        let u = q8_fixture(rank, hw, 1);
        let inj = q8_fixture(hw, streams, 2);
        let weight = |bytes, n_in, n_out| {
            Weight::from_quantized(QuantizedTensor::from_bytes(
                bytes,
                GGMLType::Q8_0,
                n_in,
                n_out,
            ))
        };
        let down = weight(&d, hw, rank);
        let up = weight(&u, rank, hw);
        let inject = weight(&inj, hw, streams);
        let mixers = vec![MixerInput {
            gamma: &gamma,
            down: &down,
            up: &up,
            inject: Some(&inject),
        }];
        let mut runtime = HcLayerRuntime::new(context, rows, streams, width, EPS, &mixers).unwrap();
        let embedding: Vec<f32> = (0..rows * width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.init_res(rows, &embedding).unwrap();
        let residual = runtime.read_res(rows).unwrap();
        let mut expected_residual = residual.clone();
        for row in 0..rows {
            for stream in 0..streams {
                let start = (row * streams + stream) * width;
                expected_residual[start..start + width]
                    .copy_from_slice(&embedding[row * width..(row + 1) * width]);
            }
        }
        let (max, relative) = error(&expected_residual, &residual);
        assert!(max < 1e-6 && relative < 1e-6, "seed: {max}, {relative}");

        let (mixed_expected, weights) =
            cpu_layer_mix(&residual, &gamma, &down, &up, &inject, streams, width, rows);
        let mixed = runtime.mix(rows, 0).unwrap();
        let (max, relative) = error(&mixed_expected, &mixed);
        assert!(max < 1e-4 && relative < 1e-4, "mix: {max}, {relative}");

        let block: Vec<f32> = (0..rows * width).map(|i| (0.17 * i as f32).cos()).collect();
        runtime.combine(rows, &block).unwrap();
        let after = runtime.read_res(rows).unwrap();
        let mut expected_after = residual.clone();
        for row in 0..rows {
            for stream in 0..streams {
                let scale = 2.0 / (1.0 + (-weights[row * streams + stream]).exp());
                for column in 0..width {
                    let index = (row * streams + stream) * width + column;
                    expected_after[index] += block[row * width + column] * scale;
                }
            }
        }
        let (max, relative) = error(&expected_after, &after);
        assert!(max < 1e-4 && relative < 1e-4, "combine: {max}, {relative}");
    }

    #[test]
    #[ignore = "requires actual Vulkan hardware"]
    fn qwen4_hc_layer_submit_cost_breakdown() {
        // What a submission costs on this device: an empty command buffer is
        // the fixed price of the fence wait, and a recorded mix is the work
        // the GPU does. The difference is what a better kernel could win.
        let context = context();
        let (rows, streams, width, rank) = (1, 4, 2048, 256);
        let hw = streams * width;
        let d = q8_fixture(hw, rank, 0);
        let u = q8_fixture(rank, hw, 1);
        let inj = q8_fixture(hw, streams, 2);
        let weight = |bytes, n_in, n_out| {
            Weight::from_quantized(QuantizedTensor::from_bytes(
                bytes,
                GGMLType::Q8_0,
                n_in,
                n_out,
            ))
        };
        let down = weight(&d, hw, rank);
        let up = weight(&u, rank, hw);
        let inject = weight(&inj, hw, streams);
        let gamma: Vec<_> = (0..hw).map(|i| 0.7 + (i % 17) as f32 * 0.033).collect();
        let mixers = vec![MixerInput {
            gamma: &gamma,
            down: &down,
            up: &up,
            inject: Some(&inject),
        }];
        let mut runtime = HcLayerRuntime::new(context, rows, streams, width, EPS, &mixers).unwrap();
        let embedding: Vec<f32> = (0..rows * width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.init_res(rows, &embedding).unwrap();

        let rounds = 200;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            let commands = super::super::TokenCommands::begin(context).unwrap();
            commands.submit_and_wait().unwrap();
        }
        let empty = start.elapsed().as_secs_f64() / rounds as f64;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            runtime.mix(rows, 0).unwrap();
        }
        let mix = start.elapsed().as_secs_f64() / rounds as f64;
        let bytes = (hw * rank + rank * hw) as f64;
        eprintln!(
            "qwen4 hc submit: empty={:.6} ms, mix={:.6} ms, work={:.6} ms, \
             effective={:.1} GB/s",
            empty * 1e3,
            mix * 1e3,
            (mix - empty) * 1e3,
            bytes / (mix - empty).max(1e-9) / 1e9,
        );
        assert!(mix > empty);

        // The same mixer over more rows: if the device is under-occupied at
        // one row, the cost per row has to fall as the rows grow.
        for batch in [1usize, 4, 16, 64] {
            let mut batched =
                HcLayerRuntime::new(context, batch, streams, width, EPS, &mixers).unwrap();
            let embedding: Vec<f32> = (0..batch * width)
                .map(|i| (0.31 * i as f32).sin())
                .collect();
            batched.init_res(batch, &embedding).unwrap();
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                batched.mix(batch, 0).unwrap();
            }
            let total = start.elapsed().as_secs_f64() / rounds as f64;
            eprintln!(
                "qwen4 hc mix rows={batch}: {:.6} ms, {:.6} ms/row, {:.1} GB/s",
                total * 1e3,
                total * 1e3 / batch as f64,
                bytes * batch as f64 / (total - empty).max(1e-9) / 1e9,
            );
        }

        // Where the time goes inside one mix.
        for (label, seconds) in runtime.probe_stages(rows, 0) {
            eprintln!("qwen4 hc stage {label}: {:.6} ms", seconds * 1e3);
        }

        // The dispatch sequence of one mix, with the grid each one uses.
        if crate::vulkan::ops::dispatch_log_enabled() {
            crate::vulkan::ops::dispatch_log_reset();
            runtime.mix(rows, 0).unwrap();
            crate::vulkan::ops::dump_dispatch_log();
        }
    }

    #[test]
    #[ignore = "requires actual Vulkan hardware"]
    fn qwen4_final_hc_native_q8_multirow() {
        let context = context();
        let (rows, streams, width, rank, vocab) = (3, 4, 64, 96, 7);
        let hw = width * streams;
        let d = q8_fixture(hw, rank, 0);
        let u = q8_fixture(rank, hw, 1);
        let l = q8_fixture(width, vocab, 2);
        let weight = |bytes, n_in, n_out| {
            Weight::from_quantized(QuantizedTensor::from_bytes(
                bytes,
                GGMLType::Q8_0,
                n_in,
                n_out,
            ))
        };
        let down = weight(&d, hw, rank);
        let up = weight(&u, rank, hw);
        let lm = weight(&l, width, vocab);
        let gamma: Vec<_> = (0..hw).map(|i| 0.7 + (i % 17) as f32 * 0.033).collect();
        let mut rt =
            HcRuntime::new(context, rows, streams, width, EPS, &gamma, &down, &up, &lm).unwrap();
        let mut actual = vec![-4321.; rows * vocab];
        for phase in [0.19, 1.58] {
            let mut input = asymmetric(rows, streams, width, phase);
            input[2 * hw..].fill(0.);
            let expected = cpu_reference(&input, &gamma, &down, &up, &lm).logits;
            let before = context.compute_stats();
            rt.forward(&input, &mut actual).unwrap();
            let stats = context.compute_stats().since(before);
            assert_eq!(stats.submissions, 1);
            assert_eq!(stats.static_uploads, 0);
            assert_eq!(stats.host_write_bytes, (rows * hw * 4) as u64);
            assert_eq!(stats.host_read_bytes, (rows * vocab * 4) as u64);
            for (a, b) in expected.chunks_exact(vocab).zip(actual.chunks_exact(vocab)) {
                let (max, relative) = error(a, b);
                assert!(
                    max <= 0.05 && relative <= 0.003,
                    "max={max}, relative={relative}"
                );
                assert_eq!(
                    crate::ops::sampling::argmax(a),
                    crate::ops::sampling::argmax(b)
                );
            }
            assert!(actual[2 * vocab..].iter().all(|x| *x == 0.0));
        }
    }

    #[test]
    #[ignore = "requires actual Vulkan hardware and local real GGUF tensors"]
    fn qwen4_final_hc_real_weights_one_resident_submission() {
        let context = context();
        // The real weights live in a local GGUF, so the test skips itself
        // when the path is not set instead of failing the whole suite.
        let Some(path) = std::env::var_os("RMI_QWEN4_HC_GGUF") else {
            eprintln!("skipped: set RMI_QWEN4_HC_GGUF to one local GGUF (first shard)");
            return;
        };
        let loader = GGUFLoader::from_file(path).unwrap();
        let (rows, streams, width, rank, vocab) = (1, 4, 2048, 256, 248320);
        let hw = streams * width;
        let gamma = load_f32_tensor_flat(&loader, "output_hc_norm.weight", hw).unwrap();
        let down = load_weight_any(
            &loader,
            "output_hc_down.weight",
            hw,
            rank,
            Some(&[GGMLType::Q8_0]),
        )
        .unwrap();
        let up = load_weight_any(
            &loader,
            "output_hc_up.weight",
            rank,
            hw,
            Some(&[GGMLType::Q8_0]),
        )
        .unwrap();
        let output = load_weight_any(
            &loader,
            "output.weight",
            width,
            vocab,
            Some(&[GGMLType::Q8_0, GGMLType::Q6K]),
        )
        .unwrap();
        let mut rt = HcRuntime::new(
            context, rows, streams, width, EPS, &gamma, &down, &up, &output,
        )
        .unwrap();
        let mut logits = vec![0.; vocab];
        let mut samples: Vec<_> = [0.17, 1.49, 2.77]
            .into_iter()
            .map(|phase| {
                (
                    format!("synthetic/{phase}"),
                    asymmetric(rows, streams, width, phase),
                )
            })
            .collect();
        if let Some(capture) = std::env::var_os("RMI_QWEN4_HC_CAPTURED_INPUT") {
            // Native little-endian F32 row from qwen4.mtp_h_input,
            // before the final HC mixer.
            let bytes = std::fs::read(capture).unwrap();
            assert_eq!(bytes.len(), hw * 4);
            let values = bytes
                .chunks_exact(4)
                .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            samples.push(("captured".to_string(), values));
        }
        for (sample, input) in samples {
            let ref_values = cpu_reference(&input, &gamma, &down, &up, &output);
            let before = context.compute_stats();
            rt.forward(&input, &mut logits).unwrap();
            let counters = context.compute_stats().since(before);
            assert_eq!(counters.submissions, 1);
            assert_eq!(counters.transfer_submissions, 0);
            assert_eq!(counters.static_uploads, 0);
            assert_eq!(counters.host_write_bytes, (hw * 4) as u64);
            assert_eq!(counters.host_read_bytes, (vocab * 4) as u64);
            let (max_abs, relative_rmse) = error(&ref_values.logits, &logits);
            let top = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            let cpu_id = top(&ref_values.logits);
            let gpu_id = top(&logits);
            eprintln!("Qwen4 HC {:?}; sample={sample}: max_abs={max_abs:.8}, rel_rmse={relative_rmse:.8}, ids={cpu_id}/{gpu_id}; {counters:?}", output.ggml_type);
            assert!(
                max_abs <= 0.05 && relative_rmse <= 0.003,
                "{max_abs}, {relative_rmse}"
            );
            assert_eq!(cpu_id, gpu_id);
        }
    }
}
