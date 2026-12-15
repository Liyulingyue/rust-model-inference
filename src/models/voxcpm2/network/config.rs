use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub(super) struct Config {
    architecture: String,
    lm_config: LmConfig,
    encoder_config: LocalConfig,
    dit_config: DitConfig,
    residual_lm_num_layers: usize,
    residual_lm_no_rope: bool,
    scalar_quantization_latent_dim: usize,
    scalar_quantization_scale: u32,
    max_length: usize,
    patch_size: usize,
    feat_dim: usize,
}

#[derive(Debug, Deserialize)]
struct LmConfig {
    hidden_size: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    num_key_value_heads: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    kv_channels: usize,
    rope_scaling: RopeScaling,
    vocab_size: usize,
    use_mup: bool,
    #[serde(default)]
    no_rope: bool,
    bos_token_id: u32,
    eos_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct RopeScaling {
    #[serde(rename = "type")]
    kind: String,
    short_factor: Vec<f32>,
    long_factor: Vec<f32>,
    original_max_position_embeddings: usize,
}

#[derive(Debug, Deserialize)]
struct LocalConfig {
    hidden_dim: usize,
    ffn_dim: usize,
    num_heads: usize,
    num_layers: usize,
    kv_channels: usize,
}

#[derive(Debug, Deserialize)]
struct DitConfig {
    #[serde(flatten)]
    stack: LocalConfig,
    #[serde(default)]
    dit_mean_mode: bool,
    cfm_config: CfmConfig,
}

#[derive(Debug, Deserialize)]
struct CfmConfig {
    solver: String,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct StackShape {
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub epsilon: f32,
}

impl StackShape {
    pub(super) fn q_width(self) -> usize {
        self.heads * self.head_dim
    }

    pub(super) fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }
}

impl Config {
    pub(super) fn parse(json: &str) -> Result<Self, String> {
        let config: Self = serde_json::from_str(json)
            .map_err(|error| format!("Invalid voxcpm2.config.json: {error}"))?;
        let lm = &config.lm_config;
        let base = config.base();
        let valid_shape = |s: StackShape, expected: [usize; 6]| {
            [s.width, s.ffn, s.heads, s.kv_heads, s.head_dim, s.layers] == expected
        };
        if config.architecture != "voxcpm2"
            || !valid_shape(base, [2048, 6144, 16, 2, 128, 28])
            || !valid_shape(config.encoder(), [1024, 4096, 16, 2, 128, 12])
            || !valid_shape(config.dit(), [1024, 4096, 16, 2, 128, 12])
            || lm.vocab_size != 73448
            || lm.bos_token_id != 1
            || lm.eos_token_id != 2
            || lm.use_mup
            || lm.no_rope
            || config.residual_lm_num_layers != 8
            || !config.residual_lm_no_rope
            || config.scalar_quantization_latent_dim != 512
            || config.scalar_quantization_scale != 9
            || config.patch_size != 4
            || config.feat_dim != 64
            || config.dit_config.dit_mean_mode
            || config.dit_config.cfm_config.solver != "euler"
        {
            return Err(
                "Configuration does not match the VoxCPM2 language and diffusion stacks".into(),
            );
        }
        let rope = &lm.rope_scaling;
        if !(1..=8192).contains(&config.max_length)
            || lm.max_position_embeddings != 32768
            || rope.original_max_position_embeddings != 32768
            || rope.kind != "longrope"
            || !lm.rope_theta.is_finite()
            || lm.rope_theta <= 0.0
            || !base.epsilon.is_finite()
            || base.epsilon <= 0.0
            || [&rope.short_factor, &rope.long_factor]
                .iter()
                .any(|factors| {
                    factors.len() != base.head_dim / 2
                        || factors.iter().any(|factor| {
                            !factor.is_finite() || *factor <= 0.0 || !factor.recip().is_finite()
                        })
                })
        {
            return Err("Invalid VoxCPM2 context, RMSNorm or LongRoPE configuration".into());
        }
        Ok(config)
    }

    pub(super) fn base(&self) -> StackShape {
        let lm = &self.lm_config;
        StackShape {
            width: lm.hidden_size,
            ffn: lm.intermediate_size,
            heads: lm.num_attention_heads,
            kv_heads: lm.num_key_value_heads,
            head_dim: lm.kv_channels,
            layers: lm.num_hidden_layers,
            epsilon: lm.rms_norm_eps,
        }
    }

    pub(super) fn residual(&self) -> StackShape {
        StackShape {
            layers: self.residual_lm_num_layers,
            ..self.base()
        }
    }

    fn local(&self, local: &LocalConfig) -> StackShape {
        StackShape {
            width: local.hidden_dim,
            ffn: local.ffn_dim,
            heads: local.num_heads,
            head_dim: local.kv_channels,
            layers: local.num_layers,
            ..self.base()
        }
    }

    pub(super) fn encoder(&self) -> StackShape {
        self.local(&self.encoder_config)
    }

    pub(super) fn dit(&self) -> StackShape {
        self.local(&self.dit_config.stack)
    }

    pub(super) fn context_len(&self) -> usize {
        self.max_length
    }

    pub(super) fn vocab_size(&self) -> usize {
        self.lm_config.vocab_size
    }

    pub(super) fn feat_dim(&self) -> usize {
        self.feat_dim
    }

    pub(super) fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub(super) fn fsq_dim(&self) -> usize {
        self.scalar_quantization_latent_dim
    }

    pub(super) fn fsq_scale(&self) -> f32 {
        self.scalar_quantization_scale as f32
    }

    pub(super) fn rope(&self) -> super::Rope {
        let lm = &self.lm_config;
        let scale = &lm.rope_scaling;
        // The reference initializes the LongRoPE table for 32768 positions,
        // which equals the original context. Thus it picks the short factors
        // and the magnitude multiplier is one. We only need the used prefix.
        super::Rope::build(
            self.context_len().max(2 * self.patch_size + 3),
            lm.kv_channels,
            lm.rope_theta,
            &scale.short_factor,
            1.0,
        )
    }
}
