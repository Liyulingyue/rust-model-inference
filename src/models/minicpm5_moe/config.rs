use super::ARCH;
use crate::core::tensor::{MetaValue, TensorSource};

#[derive(Debug)]
pub(super) struct Config {
    pub hidden: usize,
    pub context: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub norm_eps: f32,
    pub dense_width: usize,
    pub dense_layers: usize,
    pub experts: usize,
    pub selected: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub normalize: bool,
    pub scale: f32,
}

impl Config {
    pub fn load(source: &dyn TensorSource) -> Result<Self, String> {
        if source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            != Some(ARCH)
        {
            return Err(format!("expected {ARCH} weights"));
        }
        let metadata = |key| source.metadata(&format!("{ARCH}.{key}"));
        let count = |key| match metadata(key) {
            Some(MetaValue::Uint32(value)) => Ok(*value as usize),
            _ => Err(format!("missing or invalid {ARCH}.{key}")),
        };
        let number = |key| match metadata(key) {
            Some(MetaValue::Float32(value)) if value.is_finite() => Ok(*value),
            _ => Err(format!("missing or invalid {ARCH}.{key}")),
        };
        match metadata("expert_gating_func") {
            None | Some(MetaValue::Uint32(0 | 2)) => {}
            _ => return Err(format!("{ARCH} requires sigmoid expert gating")),
        }
        match metadata("rope.scaling.type") {
            None => {}
            Some(MetaValue::String(kind)) if kind == "none" => {}
            _ => return Err(format!("{ARCH} requires unscaled NeoX RoPE")),
        }

        let head_dim = count("attention.key_length")?;
        let heads = count("attention.head_count")?;
        let kv_heads = count("attention.head_count_kv")?;
        if head_dim == 0
            || !head_dim.is_multiple_of(2)
            || kv_heads == 0
            || heads == 0
            || !heads.is_multiple_of(kv_heads)
            || count("attention.value_length")? != head_dim
            || count("rope.dimension_count")? != head_dim
            || heads.checked_mul(head_dim).is_none()
        {
            return Err(format!(
                "invalid {ARCH} query, key/value or RoPE head dimensions"
            ));
        }

        let hidden = count("embedding_length")?;
        let context = count("context_length")?;
        let layers = count("block_count")?;
        let dense_width = count("feed_forward_length")?;
        let dense_layers = count("leading_dense_block_count")?;
        let experts = count("expert_count")?;
        let selected = count("expert_used_count")?;
        let expert_width = count("expert_feed_forward_length")?;
        let shared_width = count("expert_shared_count")?
            .checked_mul(expert_width)
            .ok_or("MiniCPM5 shared expert width overflow")?;
        let rope_base = number("rope.freq_base")?;
        let norm_eps = number("attention.layer_norm_rms_epsilon")?;
        let scale = number("expert_weights_scale")?;
        let normalize = match metadata("expert_weights_norm") {
            Some(MetaValue::Bool(value)) => *value,
            _ => return Err(format!("missing or invalid {ARCH}.expert_weights_norm")),
        };
        if hidden == 0 || context == 0 || layers == 0 || rope_base <= 0.0 || norm_eps <= 0.0 {
            return Err(format!(
                "invalid {ARCH} hidden, context, layer or norm configuration"
            ));
        }
        if dense_layers > layers
            || (dense_layers > 0 && dense_width == 0)
            || (dense_layers < layers && (expert_width == 0 || selected == 0 || selected > experts))
            || scale < 0.0
        {
            return Err(format!("invalid {ARCH} dense or expert configuration"));
        }
        Ok(Self {
            hidden,
            context,
            layers,
            heads,
            kv_heads,
            head_dim,
            rope_base,
            norm_eps,
            dense_width,
            dense_layers,
            experts,
            selected,
            expert_width,
            shared_width,
            normalize,
            scale: if scale == 0.0 { 1.0 } else { scale },
        })
    }

    pub fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}
