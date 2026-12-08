//! Stateless Qwen4 final-mixer and vocabulary projection island.
//! No model routing or recurrent state lives here.

use super::{
    as_u32, f32_bytes, f32_region, ArenaRegion, BatchedLinearLayout, BatchedLinearRuntime,
    GpuMatmulMode, GpuMatmulSpec, GpuWeightFormat, OperatorBindings, VulkanContext, VulkanError,
};
use crate::ops::kernel::Weight;

const ELEMENTWISE: &[u8] = include_bytes!("../../../shaders/bin/qwen4_hc_elementwise.spv");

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
        let spec = GpuMatmulSpec::prepared(weight)?;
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
        let (key, _) = runtime.ensure_weight(bytes, spec, input_width, output_width)?;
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
        let commands = (rt.begin_commands)(op.context)?;
        #[cfg(not(test))]
        let commands = super::TokenCommands::begin(op.context)?;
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
        commands.submit_and_wait()?;
        let logits = op.read_f32(final_output, output.len())?;
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(shape("non-finite logits"));
        }
        output.copy_from_slice(logits);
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
        let path = std::env::var_os("RMI_QWEN4_HC_GGUF")
            .expect("set RMI_QWEN4_HC_GGUF to one local GGUF (first shard)");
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
