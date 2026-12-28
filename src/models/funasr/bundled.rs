use crate::core::tensor::{require_tensor_type, GGMLType, MetaValue, TensorInfo, TensorSource};
use std::collections::HashMap;
use std::sync::Arc;

pub const BUNDLED_ARCH: &str = "funasr_nano";
const MATRIX_TYPES: &[GGMLType] = &[
    GGMLType::F32,
    GGMLType::F16,
    GGMLType::BF16,
    GGMLType::Q8_0,
    GGMLType::Q4K,
    GGMLType::Q5K,
    GGMLType::Q6K,
];

pub fn is_bundled_funasr(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        == Some(BUNDLED_ARCH)
}

struct Component {
    source: Arc<dyn TensorSource>,
    metadata: HashMap<&'static str, MetaValue>,
    aliases: HashMap<String, TensorInfo>,
    fsmn: HashMap<String, Vec<u8>>,
}

impl Component {
    fn new(source: Arc<dyn TensorSource>, arch: &str) -> Self {
        Self {
            source,
            metadata: HashMap::from([("general.architecture", MetaValue::String(arch.into()))]),
            aliases: HashMap::new(),
            fsmn: HashMap::new(),
        }
    }

    fn alias(
        &mut self,
        name: String,
        original: String,
        dims: &[u64],
        types: &[GGMLType],
    ) -> Result<(), String> {
        require_tensor_type(self.source.as_ref(), &original, dims, types)?;
        self.aliases
            .insert(name, self.source.tensor_info(&original).unwrap().clone());
        Ok(())
    }

    fn linear(
        &mut self,
        name: &str,
        original: &str,
        input: u64,
        output: u64,
        bias: bool,
    ) -> Result<(), String> {
        self.alias(
            format!("{name}.weight"),
            format!("{original}.weight"),
            &[input, output],
            MATRIX_TYPES,
        )?;
        if bias {
            self.alias(
                format!("{name}.bias"),
                format!("{original}.bias"),
                &[output],
                &[GGMLType::F32],
            )?;
        }
        Ok(())
    }

    fn norm(&mut self, name: &str, original: &str, dim: u64, bias: bool) -> Result<(), String> {
        for suffix in if bias {
            &["weight", "bias"][..]
        } else {
            &["weight"][..]
        } {
            self.alias(
                format!("{name}.{suffix}"),
                format!("{original}.{suffix}"),
                &[dim],
                &[GGMLType::F32],
            )?;
        }
        Ok(())
    }

    fn sanm(&mut self, name: &str, original: &str, input: u64) -> Result<(), String> {
        self.norm(
            &format!("{name}.norm1"),
            &format!("{original}.norm_attn"),
            input,
            true,
        )?;
        self.norm(
            &format!("{name}.norm2"),
            &format!("{original}.norm_ffn"),
            512,
            true,
        )?;
        self.linear(
            &format!("{name}.self_attn.linear_q_k_v"),
            &format!("{original}.attn.qkv"),
            input,
            1536,
            true,
        )?;
        self.linear(
            &format!("{name}.self_attn.linear_out"),
            &format!("{original}.attn.out"),
            512,
            512,
            true,
        )?;
        self.linear(
            &format!("{name}.feed_forward.w_1"),
            &format!("{original}.ffn.fc1"),
            512,
            2048,
            true,
        )?;
        self.linear(
            &format!("{name}.feed_forward.w_2"),
            &format!("{original}.ffn.fc2"),
            2048,
            512,
            true,
        )?;
        let alias = format!("{name}.self_attn.fsmn_block.weight");
        let tensor = format!("{original}.attn.fsmn.weight");
        self.alias(
            alias.clone(),
            tensor.clone(),
            &[11, 1, 512],
            &[GGMLType::F32, GGMLType::F16],
        )?;
        let values = super::encoder::load_f32_vec(self.source.as_ref(), &tensor)?;
        let packed = pack_fsmn(&values, 11, 512);
        let info = self.aliases.get_mut(&alias).unwrap();
        info.ggml_type = GGMLType::F32;
        info.dims = vec![512, 11];
        self.fsmn.insert(alias, packed);
        Ok(())
    }
}

fn pack_fsmn(values: &[f32], kernel: usize, channels: usize) -> Vec<u8> {
    let mut packed = Vec::with_capacity(values.len() * 4);
    for tap in 0..kernel {
        for channel in 0..channels {
            packed.extend_from_slice(&values[channel * kernel + tap].to_le_bytes());
        }
    }
    packed
}

impl TensorSource for Component {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key).or_else(|| {
            key.starts_with("tokenizer.")
                .then(|| self.source.metadata(key))
                .flatten()
        })
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.aliases.get(name)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        if let Some(bytes) = self.fsmn.get(name) {
            return Some(bytes);
        }
        self.source.tensor_slice(&self.aliases.get(name)?.name)
    }
}

/// Expose the published transcribe.cpp MLT checkpoint as the existing encoder
/// and Qwen3 decoder contracts, without copying their matrix payloads.
pub fn bundled_sources(
    source: Arc<dyn TensorSource>,
) -> Result<(Arc<dyn TensorSource>, Arc<dyn TensorSource>), String> {
    if !is_bundled_funasr(source.as_ref()) {
        return Err("Expected funasr_nano bundled GGUF".into());
    }
    if source
        .metadata("stt.variant")
        .and_then(MetaValue::to_string_val)
        != Some("fun-asr-mlt-nano-2512")
    {
        return Err("Only Fun-ASR-MLT-Nano-2512 bundled GGUF is supported".into());
    }
    for (prefix, fields) in [
        (
            "stt.funasr_nano.encoder",
            &[
                ("n_blocks", 50),
                ("tp_blocks", 20),
                ("d_model", 512),
                ("d_input", 560),
                ("n_heads", 4),
                ("d_ff", 2048),
                ("kernel_size", 11),
                ("sanm_shift", 0),
            ][..],
        ),
        (
            "stt.funasr_nano.adaptor",
            &[
                ("n_blocks", 2),
                ("encoder_dim", 512),
                ("llm_dim", 1024),
                ("pre_ffn_dim", 2048),
                ("block_ffn_dim", 256),
                ("n_heads", 8),
                ("d_head", 128),
                ("downsample_rate", 1),
            ][..],
        ),
        (
            "stt.funasr_nano.decoder",
            &[
                ("n_layers", 28),
                ("hidden_size", 1024),
                ("intermediate_size", 3072),
                ("n_heads", 16),
                ("n_kv_heads", 8),
                ("head_dim", 128),
                ("vocab_size", 151936),
                ("max_position_embeddings", 40960),
            ][..],
        ),
        (
            "stt.frontend",
            &[
                ("num_mels", 80),
                ("sample_rate", 16000),
                ("n_fft", 400),
                ("win_length", 400),
                ("hop_length", 160),
                ("lfr_m", 7),
                ("lfr_n", 6),
            ][..],
        ),
    ] {
        for &(field, expected) in fields {
            let key = format!("{prefix}.{field}");
            if source.metadata(&key).and_then(MetaValue::to_u64) != Some(expected) {
                return Err(format!(
                    "Unsupported bundled FunASR metadata {key}: expected {expected}"
                ));
            }
        }
    }
    for (key, expected) in [
        (
            "stt.funasr_nano.encoder.attention_type",
            MetaValue::String("sanm".into()),
        ),
        (
            "stt.funasr_nano.encoder.normalize_before",
            MetaValue::Bool(true),
        ),
        (
            "stt.funasr_nano.adaptor.activation",
            MetaValue::String("relu".into()),
        ),
        (
            "stt.funasr_nano.adaptor.layer_norm_eps",
            MetaValue::Float32(1e-12),
        ),
        (
            "stt.funasr_nano.adaptor.use_low_frame_rate",
            MetaValue::Bool(false),
        ),
        (
            "stt.funasr_nano.decoder.tie_word_embeddings",
            MetaValue::Bool(true),
        ),
        (
            "stt.funasr_nano.decoder.activation",
            MetaValue::String("silu".into()),
        ),
        (
            "stt.funasr_nano.decoder.rms_norm_eps",
            MetaValue::Float32(1e-6),
        ),
        (
            "stt.funasr_nano.decoder.rope_theta",
            MetaValue::Float32(1e6),
        ),
        (
            "stt.frontend.type",
            MetaValue::String("kaldi_fbank_lfr".into()),
        ),
        ("stt.frontend.window", MetaValue::String("hamming".into())),
        ("stt.frontend.normalize", MetaValue::String("none".into())),
        (
            "stt.frontend.fbank_style",
            MetaValue::String("kaldi_htk".into()),
        ),
        ("stt.frontend.dither", MetaValue::Float32(0.0)),
        ("stt.frontend.upscale_samples", MetaValue::Bool(true)),
        ("stt.frontend.snip_edges", MetaValue::Bool(true)),
        ("stt.frontend.apply_cmvn", MetaValue::Bool(false)),
    ] {
        if source.metadata(key) != Some(&expected) {
            return Err(format!(
                "Unsupported bundled FunASR metadata {key}: expected {expected:?}"
            ));
        }
    }

    let mut encoder = Component::new(Arc::clone(&source), super::ENCODER_ARCH);
    encoder.metadata.extend([
        ("funasr.layer_norm_eps", MetaValue::Float32(1e-12)),
        ("funasr.adp.use_low_frame_rate", MetaValue::Bool(false)),
    ]);
    encoder.sanm("audio_encoder.encoders0.0", "enc.encoders0.0", 560)?;
    for (group, count) in [("encoders", 49), ("tp_encoders", 20)] {
        for layer in 0..count {
            encoder.sanm(
                &format!("audio_encoder.{group}.{layer}"),
                &format!("enc.{group}.{layer}"),
                512,
            )?;
        }
    }
    for norm in ["after_norm", "tp_norm"] {
        encoder.norm(
            &format!("audio_encoder.{norm}"),
            &format!("enc.{norm}"),
            512,
            true,
        )?;
    }
    encoder.linear("audio_adaptor.linear1", "adaptor.linear1", 512, 2048, true)?;
    encoder.linear("audio_adaptor.linear2", "adaptor.linear2", 2048, 1024, true)?;
    for layer in 0..2 {
        let name = format!("audio_adaptor.blocks.{layer}");
        let original = format!("adaptor.blocks.{layer}");
        for (alias, tensor) in [("norm1", "norm_attn"), ("norm2", "norm_ffn")] {
            encoder.norm(
                &format!("{name}.{alias}"),
                &format!("{original}.{tensor}"),
                1024,
                true,
            )?;
        }
        for projection in ["q", "k", "v", "out"] {
            encoder.linear(
                &format!("{name}.self_attn.linear_{projection}"),
                &format!("{original}.attn.{projection}"),
                1024,
                1024,
                true,
            )?;
        }
        encoder.linear(
            &format!("{name}.feed_forward.w_1"),
            &format!("{original}.ffn.fc1"),
            1024,
            256,
            true,
        )?;
        encoder.linear(
            &format!("{name}.feed_forward.w_2"),
            &format!("{original}.ffn.fc2"),
            256,
            1024,
            true,
        )?;
    }

    let mut decoder = Component::new(source, "qwen3");
    decoder.metadata.extend([
        ("qwen3.embedding_length", MetaValue::Uint32(1024)),
        ("qwen3.block_count", MetaValue::Uint32(28)),
        ("qwen3.attention.head_count", MetaValue::Uint32(16)),
        ("qwen3.attention.head_count_kv", MetaValue::Uint32(8)),
        ("qwen3.attention.key_length", MetaValue::Uint32(128)),
        ("qwen3.attention.value_length", MetaValue::Uint32(128)),
        ("qwen3.feed_forward_length", MetaValue::Uint32(3072)),
        ("qwen3.context_length", MetaValue::Uint32(40960)),
        ("qwen3.vocab_size", MetaValue::Uint32(151936)),
        (
            "qwen3.attention.layer_norm_rms_epsilon",
            MetaValue::Float32(1e-6),
        ),
        ("qwen3.rope.freq_base", MetaValue::Float32(1e6)),
    ]);
    decoder.linear("token_embd", "dec.token_embd", 1024, 151936, false)?;
    decoder.norm("output_norm", "dec.output_norm", 1024, false)?;
    for layer in 0..28 {
        let name = format!("blk.{layer}");
        let original = format!("dec.layers.{layer}");
        for (alias, tensor, dim) in [
            ("attn_norm", "norm_attn", 1024),
            ("ffn_norm", "norm_ffn", 1024),
            ("attn_q_norm", "attn.q_norm", 128),
            ("attn_k_norm", "attn.k_norm", 128),
        ] {
            decoder.norm(
                &format!("{name}.{alias}"),
                &format!("{original}.{tensor}"),
                dim,
                false,
            )?;
        }
        for (alias, tensor, input, output) in [
            ("attn_q", "attn.q", 1024, 2048),
            ("attn_k", "attn.k", 1024, 1024),
            ("attn_v", "attn.v", 1024, 1024),
            ("attn_output", "attn.o", 2048, 1024),
            ("ffn_gate", "ffn.gate", 1024, 3072),
            ("ffn_up", "ffn.up", 1024, 3072),
            ("ffn_down", "ffn.down", 3072, 1024),
        ] {
            decoder.linear(
                &format!("{name}.{alias}"),
                &format!("{original}.{tensor}"),
                input,
                output,
                false,
            )?;
        }
    }
    Ok((Arc::new(encoder), Arc::new(decoder)))
}

#[cfg(test)]
mod tests {
    use super::{bundled_sources, pack_fsmn};
    use crate::core::loader::GGUFLoader;
    use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
    use std::sync::Arc;

    #[test]
    fn bundled_fsmn_kernel_becomes_tap_major() {
        let packed = pack_fsmn(&[1., 2., 3., 4., 5., 6.], 3, 2);
        let values: Vec<f32> = packed
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(values, [1., 4., 2., 5., 3., 6.]);
    }

    #[test]
    #[ignore = "requires published Fun-ASR-MLT-Nano-2512 bundled GGUF"]
    fn bundled_mlt_matches_official_prompt_ids() {
        let path = std::env::var("FUNASR_MLT_GGUF").expect("FUNASR_MLT_GGUF is required");
        let source = Arc::new(GGUFLoader::from_file(std::path::Path::new(&path)).unwrap());
        let (encoder, decoder) = bundled_sources(source).unwrap();
        let config = super::super::FunAsrConfig::from_source(encoder.as_ref()).unwrap();
        assert!(!config.use_low_frame_rate);
        assert_eq!(config.layer_norm_eps, 1e-12);
        let tokenizer =
            BPETokenizer::from_gguf_metadata(|key| decoder.metadata(key).cloned()).unwrap();
        let options = EncodeOptions {
            add_special: false,
            parse_special: true,
        };
        let korean = super::super::model::transcription_prompt(Some("ko")).unwrap();
        assert_eq!(
            tokenizer.encode(&korean, options),
            [
                151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198,
                105761, 46670, 61443, 12857, 101129, 16744, 5122,
            ]
        );
        let automatic = super::super::model::transcription_prompt(None).unwrap();
        assert_eq!(
            tokenizer.encode(&automatic, options),
            [
                151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198,
                105761, 46670, 61443, 5122,
            ]
        );
        assert_eq!(
            tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", options),
            [151645, 198, 151644, 77091, 198,]
        );
    }
}
