//! Explicit runtime dispatch for hybrid text architectures.

use crate::core::scratchpad::KvCache;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::models::edge0::Edge0Model;
use crate::models::qwen35::trunk::session::HybridTrunkModel;
use crate::models::qwen35::trunk::HybridTrunk;
use crate::models::qwen35::{Qwen35Model, Qwen35Scratchpad, VisionGrid};
use crate::models::qwen4::Qwen4Model;
use crate::ops::generation_runtime::VideoInput;
use std::sync::Arc;

type VideoProjection = Result<(Vec<VisionGrid>, Vec<f32>), String>;

pub(crate) struct VideoProcessor {
    pub validate: fn(&VideoInput, usize) -> Result<(), String>,
    pub encode: fn(&dyn TensorSource, &VideoInput, &Arc<ComputePool>) -> VideoProjection,
}

/// Checkpoint-specific behavior that cannot be inferred from the shared architecture.
pub(crate) struct Capabilities {
    pub video: Option<VideoProcessor>,
    pub strict_native_mtp: bool,
    /// The 32x32 projection changes the FP32 reduction order.
    #[cfg(feature = "vulkan")]
    pub tiled_q8_prefill: bool,
    pub prompt_starts_thinking: Option<fn(&BPETokenizer, &[u32]) -> bool>,
}

pub(crate) fn capabilities(source: &dyn TensorSource) -> Capabilities {
    if super::unimerge::is_model(source) {
        return Capabilities {
            video: Some(VideoProcessor {
                validate: super::unimerge::validate_video,
                encode: super::unimerge::encode_video,
            }),
            strict_native_mtp: true,
            #[cfg(feature = "vulkan")]
            tiled_q8_prefill: true,
            prompt_starts_thinking: Some(super::unimerge::prompt_starts_thinking),
        };
    }
    Capabilities {
        video: None,
        strict_native_mtp: false,
        #[cfg(feature = "vulkan")]
        tiled_q8_prefill: false,
        prompt_starts_thinking: None,
    }
}

pub enum HybridTextModel<'a> {
    Qwen35(Qwen35Model<'a>),
    Qwen4(Qwen4Model<'a>),
    Edge0(Edge0Model<'a>),
    SenseNova(crate::models::sensenova_loop::SenseNovaLoopModel<'a>),
    AceMusic(crate::models::ace_music::session::AceMusicModel<'a>),
}

impl<'a> HybridTextModel<'a> {
    pub fn from_source(source: &'a dyn TensorSource) -> Result<Self, String> {
        match source
            .metadata("general.architecture")
            .and_then(|value| value.to_string_val())
        {
            Some("qwen35") if crate::models::unimerge::is_model(source) => {
                Ok(Self::Qwen35(crate::models::unimerge::load_trunk(source)?))
            }
            Some("qwen35") if crate::models::wall_brain::is_model(source) => {
                Ok(Self::Qwen35(crate::models::wall_brain::load(source)?))
            }
            // `qwen35moe` rides the shared trunk: the attention and SSM tensors
            // match `qwen35` and only the FFN differs, which the trunk's MoE
            // hook carries.
            Some("qwen35" | "qwen35moe") => Ok(Self::Qwen35(Qwen35Model::from_source(source)?)),
            Some("qwen4exp") => Ok(Self::Qwen4(Qwen4Model::from_qwen4_source(source)?)),
            Some("sensenova_loop") => Ok(Self::SenseNova(
                crate::models::sensenova_loop::SenseNovaLoopModel::from_source(source)?,
            )),
            Some(crate::models::edgeinstant::ARCH) => {
                Ok(Self::Qwen35(crate::models::edgeinstant::thinker(source)?))
            }
            Some("edge0") => Ok(Self::Edge0(Edge0Model::from_source(source)?)),
            Some("ace_music") => Ok(Self::AceMusic(
                crate::models::ace_music::session::AceMusicModel::from_source(source)?,
            )),
            arch => Err(format!("Unsupported hybrid architecture: {arch:?}")),
        }
    }

    /// Tell the model how many token positions it has to cover.
    ///
    /// The ACE-Music package builds its loop's initial state table from the
    /// KV cache's capacity, which the caller only knows after the model is
    /// loaded.
    pub fn set_capacity(&mut self, capacity: usize) {
        if let Self::AceMusic(model) = self {
            model.set_capacity(capacity);
        }
    }

    pub fn trunk(&self) -> &HybridTrunk<'a> {
        match self {
            Self::Qwen35(model) => model,
            Self::Qwen4(model) => model,
            Self::Edge0(model) => &model.trunk,
            Self::SenseNova(model) => &model.trunk,
            Self::AceMusic(model) => &model.trunk,
        }
    }
}

impl<'m> HybridTrunkModel<'m> for HybridTextModel<'m> {
    fn trunk(&self) -> &HybridTrunk<'m> {
        self.trunk()
    }

    fn forward_at(
        &mut self,
        n_tokens: usize,
        base_position: usize,
        kv_cache: &mut KvCache,
        scratch: &mut Qwen35Scratchpad,
        pool: &ComputePool,
        positions: &[[usize; 4]],
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Qwen35(model) => {
                model.forward_at(n_tokens, base_position, kv_cache, scratch, pool, positions)
            }
            Self::Qwen4(model) => {
                model.forward_at(n_tokens, base_position, kv_cache, scratch, pool, positions)
            }
            Self::SenseNova(model) => {
                model.forward_at(n_tokens, base_position, kv_cache, scratch, pool, positions)
            }
            Self::AceMusic(model) => {
                model.forward_at(n_tokens, base_position, kv_cache, scratch, pool, positions)
            }
            Self::Edge0(model) => {
                model.forward_at(n_tokens, base_position, kv_cache, scratch, pool, positions)
            }
        }
    }

    #[cfg(feature = "vulkan")]
    fn supports_vulkan(&self) -> bool {
        matches!(self, Self::Qwen35(_) | Self::SenseNova(_))
    }

    #[cfg(feature = "vulkan")]
    fn stream_routing(&self) -> Option<crate::models::sensenova_loop::StreamRouting<'_, 'm>> {
        match self {
            Self::SenseNova(model) => model.stream_routing(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{MetaValue, TensorInfo};

    struct Edge0Source(MetaValue);
    impl TensorSource for Edge0Source {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            (key == "general.architecture").then_some(&self.0)
        }
        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            None
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn edge0_dispatch_uses_edge0_metadata() {
        let source = Edge0Source(MetaValue::String("edge0".into()));
        let error = match HybridTextModel::from_source(&source) {
            Ok(_) => panic!("incomplete Edge0 source must fail"),
            Err(error) => error,
        };
        assert!(error.contains("edge0.embedding_length"), "{error}");
    }
}
