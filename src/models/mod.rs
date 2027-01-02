pub mod ace_music;
pub mod aion;
pub mod arktts;
pub mod audio8;
pub mod audio_enhancement;
pub mod bert_family;
pub mod bge_vl;
pub mod bitnet;
pub mod breeze;
/// Renamed to [`crate::prompt::legacy`].
///
/// Kept as a deprecated re-export so moving the module was not a breaking
/// change for anyone importing `rust_model_inference::models::chat_template`.
#[deprecated(note = "use crate::prompt::legacy instead")]
pub mod chat_template {
    pub use crate::prompt::legacy::*;
}

pub mod clm;
pub mod cohere_asr_v2;
pub mod confucius4_t3po;
pub(crate) use confucius4_t3po::translation;
pub mod d3_nano;
pub mod d3_turbo;
pub mod decision;
pub mod decoder_embedding;
pub mod dflash;
pub mod diffusion;
pub mod dory;
pub mod dots;
pub mod dots_scribe;
pub mod drama3;
pub mod edge0;
pub mod edgeinstant;
pub mod embeddinggemma2;
pub mod falcon_h1;
pub mod flung;
pub mod funasr;
pub mod gemma2;
pub mod gemma3;
pub mod gemma4;
pub mod gemma_embedding;
pub mod gliner;
pub mod gliner_boundary;
pub mod gliner_ettin;
pub mod hy_simulmt;
pub mod hybrid;
pub mod idol;
pub mod inkling2;
pub mod laya;
pub mod lfm2;
pub mod lfm25;
pub mod lfm2moe;
pub mod lfm3;
pub mod llama;
pub mod mage_vl;
pub mod mellum;
pub mod minicpm5_moe;
pub mod minicpmo;
pub mod minicpmv;
pub mod motubrain2;
pub(crate) mod muse_glimmer;
pub mod nemotron_h;
pub mod nemotron_reuse;
pub mod occamy;
pub mod ocria;
pub mod paddleocr_vl;
pub mod phi3;
pub mod pivo;
pub mod qwen3;
pub mod qwen35;
pub mod qwen4;
pub mod qwen_drive;
pub mod sensenova_loop;
pub mod sophon_realtime;
pub mod spark;
pub(crate) mod template_text;
pub mod tessera;
pub mod thx02;
pub mod timestral;
pub mod underdog_woof;
pub mod unimerge;
pub mod unlimited_ocr;
pub mod unlimited_svg;
pub mod vela3;
pub mod vibevoice_asr;
pub mod voxcpm2;
pub mod voxlock;
pub mod wall_brain;
pub mod wevisone_vl;
pub mod xing4_0;
pub mod yue2;
pub mod zdt;

/// Why an audio enhancement request failed.
///
/// `Input` is a problem with the submitted audio (bad container, wrong format,
/// too long); `Internal` is a model or runtime defect. The HTTP layer answers
/// `400` and `500` respectively, so a broken checkpoint is never reported as a
/// bad upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnhanceError {
    Input(String),
    Internal(String),
}

impl EnhanceError {
    pub fn message(&self) -> &str {
        match self {
            Self::Input(message) | Self::Internal(message) => message,
        }
    }
}

impl std::fmt::Display for EnhanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}
