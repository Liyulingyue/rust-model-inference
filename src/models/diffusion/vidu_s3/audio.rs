//! Fixed silent-audio conditioning shipped with Vidu-S3-VTuber.

use std::path::Path;

use crate::format::safetensors::SafetensorSource;
use crate::ops::nn::load_float_values;

use super::model::AUDIO_CHANNELS;

const DAC_CHANNELS: usize = 64;
const SPEECH_CHANNELS: usize = 768;
const HEAD_TOKENS: usize = 8;
const BODY_TOKENS: usize = 25;

pub(crate) struct FixedAudioEmbedding {
    head: Vec<f32>,
    first_body: Vec<f32>,
    body: Vec<f32>,
}

impl FixedAudioEmbedding {
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let source = SafetensorSource::open(&[path])?;
        let head_dac = read_part(&source, "head_dac", DAC_CHANNELS, HEAD_TOKENS)?;
        let head_speech = read_part(&source, "head_speech", SPEECH_CHANNELS, HEAD_TOKENS)?;
        let first_dac = read_part(&source, "dac_first", DAC_CHANNELS, BODY_TOKENS)?;
        let speech = read_part(&source, "speech", SPEECH_CHANNELS, BODY_TOKENS)?;
        let dac = read_part(&source, "dac", DAC_CHANNELS, BODY_TOKENS)?;
        Ok(Self {
            head: merge(&head_dac, &head_speech, HEAD_TOKENS),
            first_body: merge(&first_dac, &speech, BODY_TOKENS),
            body: merge(&dac, &speech, BODY_TOKENS),
        })
    }

    pub(crate) fn chunk(&self, chunk_id: usize) -> &[f32] {
        if chunk_id == 0 {
            &self.head
        } else if chunk_id == 1 {
            &self.first_body
        } else {
            &self.body
        }
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        let expected_head = HEAD_TOKENS * AUDIO_CHANNELS;
        let expected_body = BODY_TOKENS * AUDIO_CHANNELS;
        if self.head.len() != expected_head
            || self.first_body.len() != expected_body
            || self.body.len() != expected_body
            || self
                .head
                .iter()
                .chain(&self.first_body)
                .chain(&self.body)
                .any(|value| !value.is_finite())
        {
            return Err("Invalid Vidu fixed audio embedding".into());
        }
        Ok(())
    }
}

fn read_part(
    source: &SafetensorSource,
    name: &str,
    channels: usize,
    tokens: usize,
) -> Result<Vec<f32>, String> {
    load_float_values(source, name, &[tokens as u64, channels as u64, 1])
}

fn merge(dac: &[f32], speech: &[f32], tokens: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(tokens * (DAC_CHANNELS + SPEECH_CHANNELS));
    for token in 0..tokens {
        for channel in 0..DAC_CHANNELS {
            output.push(dac[channel * tokens + token]);
        }
        for channel in 0..SPEECH_CHANNELS {
            output.push(speech[channel * tokens + token]);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concatenates_dac_and_speech_per_token() {
        let mut dac = vec![0.0; DAC_CHANNELS * 2];
        dac[0] = 1.0;
        dac[1] = 2.0;
        let mut speech = vec![0.0; SPEECH_CHANNELS * 2];
        speech[0] = 3.0;
        speech[1] = 4.0;
        let merged = merge(&dac, &speech, 2);
        assert_eq!(merged.len(), 2 * AUDIO_CHANNELS);
        assert_eq!(merged[0], 1.0);
        assert_eq!(merged[DAC_CHANNELS], 3.0);
        assert_eq!(merged[AUDIO_CHANNELS], 2.0);
        assert_eq!(merged[AUDIO_CHANNELS + DAC_CHANNELS], 4.0);
    }
}
