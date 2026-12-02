//! The 16 kHz Silero VAD graph used by Sophon-Realtime.

use super::{require_string, require_u64, ARCH};
use crate::compute::ComputePolicy;
use crate::core::tensor::{load_f32_tensor, require_tensor_meta, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::{dot_f32, nn::conv1d};
use std::sync::Arc;

const ONNX_SHA256: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";
const FRAME_SAMPLES: usize = 512;
const CONTEXT_SAMPLES: usize = 64;
const HIDDEN_SIZE: usize = 128;
const GATE_COUNT: usize = 4 * HIDDEN_SIZE;
const FFT_SIZE: usize = 256;
const BINS: usize = FFT_SIZE / 2 + 1;
const STFT_SHAPE: [usize; 3] = [2 * BINS, 1, FFT_SIZE];
const ENCODER_LAYERS: [(usize, usize, usize); 4] = [
    (BINS, 128, 1),
    (128, 64, 2),
    (64, 64, 2),
    (64, HIDDEN_SIZE, 1),
];

struct EncoderConv {
    weight: Vec<f32>,
    bias: Vec<f32>,
    shape: [usize; 3],
    stride: usize,
}

/// Validated F32 weights that can be shared across connections.
pub struct SileroVadModel {
    stft_basis: Vec<f32>,
    encoder: Vec<EncoderConv>,
    input_weight: Vec<f32>,
    hidden_weight: Vec<f32>,
    input_bias: Vec<f32>,
    hidden_bias: Vec<f32>,
    output_weight: Vec<f32>,
    output_bias: f32,
}

/// Recurrent state for one stream of 16 kHz mono audio frames.
pub struct SileroVadSession {
    model: Arc<SileroVadModel>,
    pool: ComputePool,
    context: [f32; CONTEXT_SAMPLES],
    hidden: [f32; HIDDEN_SIZE],
    cell: [f32; HIDDEN_SIZE],
}

fn load_finite_f32(
    source: &dyn TensorSource,
    name: &str,
    dims: &[u64],
) -> Result<Vec<f32>, String> {
    require_tensor_meta(source, name, dims, &[GGMLType::F32])?;
    let values = load_f32_tensor(source, name, dims)?;
    if !values.iter().all(|value| value.is_finite()) {
        return Err(format!("Sophon VAD tensor {name} has non-finite values"));
    }
    Ok(values)
}

impl SileroVadModel {
    #[cfg(test)]
    pub(crate) fn for_session_test() -> Arc<Self> {
        Arc::new(Self {
            stft_basis: vec![0.0; FFT_SIZE * 2 * BINS],
            encoder: ENCODER_LAYERS
                .into_iter()
                .map(|(input, output, stride)| EncoderConv {
                    weight: vec![0.0; output * input * 3],
                    bias: vec![0.0; output],
                    shape: [output, input, 3],
                    stride,
                })
                .collect(),
            input_weight: vec![0.0; GATE_COUNT * HIDDEN_SIZE],
            hidden_weight: vec![0.0; GATE_COUNT * HIDDEN_SIZE],
            input_bias: vec![0.0; GATE_COUNT],
            hidden_bias: vec![0.0; GATE_COUNT],
            output_weight: vec![0.0; HIDDEN_SIZE],
            output_bias: -16.0,
        })
    }

    pub fn from_source(source: &dyn TensorSource) -> Result<Self, String> {
        require_string(source, "general.architecture", ARCH)?;
        require_string(source, "sophon_realtime.component", "vad")?;
        require_string(source, "sophon_realtime.vad.onnx_sha256", ONNX_SHA256)?;
        require_u64(source, "sophon_realtime.vad.sample_rate", 16_000)?;
        require_u64(
            source,
            "sophon_realtime.vad.frame_samples",
            FRAME_SAMPLES as u64,
        )?;

        let stft_basis = load_finite_f32(
            source,
            "vad.stft.forward_basis_buffer",
            &[FFT_SIZE as u64, 1, (2 * BINS) as u64],
        )?;
        let mut encoder = Vec::with_capacity(ENCODER_LAYERS.len());
        for (layer, (in_channels, out_channels, stride)) in ENCODER_LAYERS.into_iter().enumerate() {
            let name = format!("vad.encoder.{layer}.reparam_conv");
            encoder.push(EncoderConv {
                weight: load_finite_f32(
                    source,
                    &format!("{name}.weight"),
                    &[3, in_channels as u64, out_channels as u64],
                )?,
                bias: load_finite_f32(source, &format!("{name}.bias"), &[out_channels as u64])?,
                shape: [out_channels, in_channels, 3],
                stride,
            });
        }
        let lstm_shape = [HIDDEN_SIZE as u64, GATE_COUNT as u64];
        let lstm_bias_shape = [GATE_COUNT as u64];
        Ok(Self {
            stft_basis,
            encoder,
            input_weight: load_finite_f32(source, "vad.decoder.rnn.weight_ih", &lstm_shape)?,
            hidden_weight: load_finite_f32(source, "vad.decoder.rnn.weight_hh", &lstm_shape)?,
            input_bias: load_finite_f32(source, "vad.decoder.rnn.bias_ih", &lstm_bias_shape)?,
            hidden_bias: load_finite_f32(source, "vad.decoder.rnn.bias_hh", &lstm_bias_shape)?,
            output_weight: load_finite_f32(
                source,
                "vad.decoder.decoder.2.weight",
                &[1, HIDDEN_SIZE as u64, 1],
            )?,
            output_bias: load_finite_f32(source, "vad.decoder.decoder.2.bias", &[1])?[0],
        })
    }

    pub fn new_session(self: &Arc<Self>) -> SileroVadSession {
        SileroVadSession {
            model: Arc::clone(self),
            pool: ComputePool::new(1),
            context: [0.0; CONTEXT_SAMPLES],
            hidden: [0.0; HIDDEN_SIZE],
            cell: [0.0; HIDDEN_SIZE],
        }
    }

    fn encode(&self, pool: &ComputePool, padded: &[f32]) -> Result<Vec<f32>, String> {
        let (spectrum, [_, frames]) = conv1d(
            pool,
            padded,
            [1, padded.len()],
            &self.stft_basis,
            STFT_SHAPE,
            None,
            FFT_SIZE / 2,
            0,
            1,
            1,
        )?;
        let (real, imaginary) = spectrum.split_at(BINS * frames);
        let mut values: Vec<_> = real
            .iter()
            .zip(imaginary)
            .map(|(&re, &im)| (re * re + im * im).sqrt())
            .collect();
        if !values.iter().all(|value| value.is_finite()) {
            return Err("Sophon VAD produced a non-finite spectrum".into());
        }
        let mut shape = [BINS, frames];
        for layer in &self.encoder {
            (values, shape) = conv1d(
                pool,
                &values,
                shape,
                &layer.weight,
                layer.shape,
                Some(&layer.bias),
                layer.stride,
                1,
                1,
                1,
            )?;
            for value in &mut values {
                if !value.is_finite() {
                    return Err("Sophon VAD produced a non-finite encoder activation".into());
                }
                *value = value.max(0.0);
            }
        }
        debug_assert_eq!(shape, [HIDDEN_SIZE, 1]);
        Ok(values)
    }
}

impl SileroVadSession {
    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.hidden.fill(0.0);
        self.cell.fill(0.0);
    }

    /// Score the next frame and advance the stream on success.
    pub fn score(&mut self, frame: &[f32; FRAME_SAMPLES]) -> Result<f32, String> {
        if !frame.iter().all(|value| value.is_finite()) {
            return Err("Sophon VAD frame contains non-finite audio".into());
        }
        let mut padded = [0.0; FRAME_SAMPLES + 2 * CONTEXT_SAMPLES];
        let (audio, right_pad) = padded.split_at_mut(CONTEXT_SAMPLES + FRAME_SAMPLES);
        audio[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        audio[CONTEXT_SAMPLES..].copy_from_slice(frame);
        // Reflect without repeating the right boundary sample.
        for (i, value) in right_pad.iter_mut().enumerate() {
            *value = frame[FRAME_SAMPLES - 2 - i];
        }

        let _cpu_scope = ComputePolicy::Cpu.enter_legacy_scope();
        let encoded = self.model.encode(&self.pool, &padded)?;
        let mut gates = [0.0; GATE_COUNT];
        for (gate, value) in gates.iter_mut().enumerate() {
            let row = gate * HIDDEN_SIZE..(gate + 1) * HIDDEN_SIZE;
            let input = dot_f32(&self.model.input_weight[row.clone()], &encoded, HIDDEN_SIZE);
            let recurrent = dot_f32(&self.model.hidden_weight[row], &self.hidden, HIDDEN_SIZE);
            *value =
                (input + self.model.input_bias[gate]) + (recurrent + self.model.hidden_bias[gate]);
        }
        if !gates.iter().all(|value| value.is_finite()) {
            return Err("Sophon VAD produced non-finite LSTM gates".into());
        }

        let mut hidden = [0.0; HIDDEN_SIZE];
        let mut cell = [0.0; HIDDEN_SIZE];
        // The raw Torch weights are in input, forget, candidate, output order.
        for channel in 0..HIDDEN_SIZE {
            let input = sigmoid(gates[channel]);
            let forget = sigmoid(gates[HIDDEN_SIZE + channel]);
            let candidate = gates[2 * HIDDEN_SIZE + channel].tanh();
            let output = sigmoid(gates[3 * HIDDEN_SIZE + channel]);
            cell[channel] = forget * self.cell[channel] + input * candidate;
            hidden[channel] = output * cell[channel].tanh();
        }
        let projection = hidden.map(|value| value.max(0.0));
        let logit =
            dot_f32(&self.model.output_weight, &projection, HIDDEN_SIZE) + self.model.output_bias;
        if !logit.is_finite() || !cell.iter().chain(&hidden).all(|value| value.is_finite()) {
            return Err("Sophon VAD produced a non-finite logit or recurrent state".into());
        }

        self.hidden = hidden;
        self.cell = cell;
        self.context
            .copy_from_slice(&frame[FRAME_SAMPLES - CONTEXT_SAMPLES..]);
        Ok(sigmoid(logit))
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::loader::GGUFLoader;

    #[test]
    #[ignore = "requires SOPHON_VAD_GGUF and SOPHON_VAD_REPLAY"]
    fn five_recurrent_frames_match_pinned_onnx_runtime() {
        const PROBABILITY_ATOL: f32 = 1e-5;
        const STATE_ATOL: f32 = 5e-5;
        const RECORD_SIZE: usize = FRAME_SAMPLES + 1 + 2 * HIDDEN_SIZE + CONTEXT_SAMPLES;

        let source = GGUFLoader::from_file(std::env::var_os("SOPHON_VAD_GGUF").unwrap()).unwrap();
        let model = Arc::new(SileroVadModel::from_source(&source).unwrap());
        let bytes = std::fs::read(std::env::var_os("SOPHON_VAD_REPLAY").unwrap()).unwrap();
        assert_eq!(bytes.len(), 5 * RECORD_SIZE * size_of::<f32>());
        let replay: Vec<f32> = bytes
            .chunks_exact(size_of::<f32>())
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        assert!(replay.iter().all(|value| value.is_finite()));

        let mut session = model.new_session();
        let mut other = model.new_session();
        let mut max_probability_error = 0.0f32;
        let mut max_state_error = 0.0f32;
        let mut first_score = 0.0;
        for (index, record) in replay.chunks_exact(RECORD_SIZE).enumerate() {
            let (frame, expected) = record.split_at(FRAME_SAMPLES);
            let frame: &[f32; FRAME_SAMPLES] = frame.try_into().unwrap();
            let score = session.score(frame).unwrap();
            if index == 0 {
                first_score = score;
            }
            let probability_error = (score - expected[0]).abs();
            let (state, context) = expected[1..].split_at(2 * HIDDEN_SIZE);
            let state_error = session
                .hidden
                .iter()
                .chain(&session.cell)
                .zip(state)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0f32, f32::max);
            assert!(
                probability_error <= PROBABILITY_ATOL,
                "frame {index}: {probability_error}"
            );
            assert!(state_error <= STATE_ATOL, "frame {index}: {state_error}");
            assert!(session
                .context
                .iter()
                .zip(context)
                .all(|(actual, expected)| { actual.to_bits() == expected.to_bits() }));
            max_probability_error = max_probability_error.max(probability_error);
            max_state_error = max_state_error.max(state_error);
        }

        let previous = (session.hidden, session.cell, session.context);
        assert!(session.score(&[f32::NAN; FRAME_SAMPLES]).is_err());
        assert_eq!((session.hidden, session.cell, session.context), previous);
        let first_frame = replay[..FRAME_SAMPLES].try_into().unwrap();
        assert_eq!(other.score(first_frame).unwrap(), first_score);
        session.reset();
        assert_eq!(session.hidden, [0.0; HIDDEN_SIZE]);
        assert_eq!(session.cell, [0.0; HIDDEN_SIZE]);
        assert_eq!(session.context, [0.0; CONTEXT_SAMPLES]);
        assert_eq!(session.score(first_frame).unwrap(), first_score);
        eprintln!(
            "Silero VAD 5 frames: probability max_abs={max_probability_error:e}, state max_abs={max_state_error:e}"
        );
    }
}
