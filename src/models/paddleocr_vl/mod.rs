//! PaddleOCR-VL's element recognizer. The checkpoint contains the SigLIP
//! vision encoder, 2x2 projector, and Ernie decoder in one tensor source.
mod compute;
mod decoder;
mod input;
mod vision;

pub(crate) use input::MAX_IMAGE_BYTES;
pub use input::{decode_image, Task};

use crate::compute::ComputePolicy;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::format::ggufrs::{open_model_source, ComponentRole};
use crate::format::safetensors::SafetensorSource;
use crate::ops::generation_runtime::{Finish, Flow, GeneratedText, TokenSink};
use image::RgbImage;
use serde_json::Value;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

pub const ARCH: &str = "paddleocr_vl";
pub const DEFAULT_MAX_TOKENS: usize = 512;
pub const MAX_CONTEXT: usize = 131_072;
const TEMPLATE: &str = include_str!("chat_template.jinja");
const HIDDEN: usize = 1024;

pub fn matches_directory(path: &Path) -> bool {
    path.is_dir()
        && read_text(path, "config.json")
            .ok()
            .and_then(|config| serde_json::from_str::<Value>(&config).ok())
            .is_some_and(|config| config["model_type"] == ARCH)
}

pub fn matches_source(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        == Some(ARCH)
}

fn read_text(root: &Path, name: &str) -> Result<String, String> {
    let path = root.join(name);
    std::fs::read_to_string(&path).map_err(|e| format!("Read {}: {e}", path.display()))
}

fn check_contract(expected: &Value, actual: &Value, path: &str) -> Result<(), String> {
    if let Some(fields) = expected.as_object() {
        for (key, value) in fields {
            let path = format!("{path}.{key}");
            let field = actual
                .get(key)
                .ok_or_else(|| format!("Missing PaddleOCR-VL {path}"))?;
            check_contract(value, field, &path)?;
        }
        return Ok(());
    }
    let equal = if expected.is_number() {
        expected.as_f64() == actual.as_f64()
    } else {
        expected == actual
    };
    if !equal {
        return Err(format!(
            "Unsupported PaddleOCR-VL {path}: {actual}; expected {expected}"
        ));
    }
    Ok(())
}

fn validate_contract(
    config: &str,
    preprocessor: &str,
    generation: &str,
    template: &str,
) -> Result<(), String> {
    let expected: Value = serde_json::from_str(include_str!("contract.json"))
        .expect("compiled PaddleOCR-VL contract");
    for (name, text) in [
        ("config", config),
        ("preprocessor", preprocessor),
        ("generation", generation),
    ] {
        let value = serde_json::from_str(text).map_err(|e| format!("PaddleOCR-VL {name}: {e}"))?;
        check_contract(&expected[name], &value, name)?;
    }
    if template.trim_end() != TEMPLATE.trim_end() {
        return Err("Unsupported PaddleOCR-VL chat_template.jinja".into());
    }
    Ok(())
}

#[derive(Debug)]
pub enum Error {
    Invalid(String),
    Inference(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) | Self::Inference(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}

/// Owns the mapped weights and serializes requests through the compute pool.
/// Each request starts with an empty logical F32 KV cache.
pub struct Model {
    source: Box<dyn TensorSource>,
    tokenizer: Tokenizer,
    pool: Arc<ComputePool>,
    request: Mutex<RequestCache>,
    attention_pool: rayon::ThreadPool,
    policy: ComputePolicy,
    max_context: usize,
}

#[derive(Default)]
struct RequestCache {
    vision: vision::DeviceCache,
    decoder: decoder::DeviceCache,
}

impl Model {
    pub fn load(
        path: &Path,
        threads: usize,
        max_context: usize,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        if path.is_dir() {
            validate_contract(
                &read_text(path, "config.json")?,
                &read_text(path, "preprocessor_config.json")?,
                &read_text(path, "generation_config.json")?,
                &read_text(path, "chat_template.jinja")?,
            )?;
            let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
                .map_err(|e| format!("PaddleOCR-VL tokenizer.json: {e}"))?;
            let source = SafetensorSource::open(&[path.join("model.safetensors")])?;
            Self::from_parts(Box::new(source), tokenizer, threads, max_context, policy)
        } else {
            let source = open_model_source(path, ComponentRole::Llm).map_err(|e| e.to_string())?;
            Self::from_gguf(source, threads, max_context, policy)
        }
    }

    pub fn from_gguf(
        source: Box<dyn TensorSource>,
        threads: usize,
        max_context: usize,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        if !matches_source(source.as_ref()) {
            return Err("Expected general.architecture=paddleocr_vl".into());
        }
        let meta = |key| {
            source
                .metadata(key)
                .and_then(|v| v.to_string_val())
                .ok_or_else(|| format!("Missing PaddleOCR-VL metadata {key}"))
        };
        validate_contract(
            meta("paddleocr_vl.config")?,
            meta("paddleocr_vl.preprocessor")?,
            meta("paddleocr_vl.generation")?,
            meta("tokenizer.chat_template")?,
        )?;
        let tokenizer = Tokenizer::from_bytes(meta("tokenizer.huggingface.json")?.as_bytes())
            .map_err(|e| format!("PaddleOCR-VL embedded tokenizer: {e}"))?;
        Self::from_parts(source, tokenizer, threads, max_context, policy)
    }

    fn from_parts(
        source: Box<dyn TensorSource>,
        tokenizer: Tokenizer,
        threads: usize,
        max_context: usize,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        if !(1..=MAX_CONTEXT).contains(&max_context) {
            return Err(format!(
                "PaddleOCR-VL --max-context must be in 1..={MAX_CONTEXT}"
            ));
        }
        policy.check_build()?;
        if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
            return Err("PaddleOCR-VL strict Vulkan conflicts with scalar-only diagnostics".into());
        }
        input::validate_tokenizer(&tokenizer)?;
        let decoder = decoder::Decoder::load(source.as_ref())?;
        let vision = vision::Vision::load(source.as_ref())?;
        let policy = if policy == ComputePolicy::Auto && crate::ops::scalar_mode() {
            eprintln!("compute requested=Auto backend=Cpu reason=scalar_diagnostics");
            ComputePolicy::Cpu
        } else {
            policy
        };
        #[cfg(feature = "vulkan")]
        let policy = match policy.context().map_err(|e| e.to_string())? {
            Some(context) => {
                if policy == ComputePolicy::Vulkan {
                    decoder
                        .validate_device(context)
                        .map_err(|err| format!("PaddleOCR-VL strict Vulkan: {err}"))?;
                    vision
                        .validate_device(context)
                        .map_err(|err| format!("PaddleOCR-VL strict Vulkan vision: {err}"))?;
                }
                policy
            }
            None => ComputePolicy::Cpu,
        };
        #[cfg(not(feature = "vulkan"))]
        let policy = {
            if policy == ComputePolicy::Auto {
                eprintln!("compute requested=Auto backend=Cpu reason=build_without_vulkan");
            }
            ComputePolicy::Cpu
        };
        drop(decoder);
        drop(vision);
        let threads = threads.max(1);
        Ok(Self {
            source,
            tokenizer,
            pool: Arc::new(ComputePool::new(threads)),
            request: Mutex::default(),
            attention_pool: rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| format!("PaddleOCR-VL attention thread pool: {e}"))?,
            policy,
            max_context,
        })
    }

    pub fn recognize(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_tokens: usize,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, Error> {
        self.generate(
            self.prepare_recognition(image, instruction, max_tokens)?,
            sink,
        )
    }

    pub(crate) fn prepare_recognition(
        &self,
        image: &RgbImage,
        instruction: &str,
        max_tokens: usize,
    ) -> Result<Prepared, Error> {
        self.prepare(Some(image), instruction, None, max_tokens)
    }

    pub(crate) fn generate(
        &self,
        input: Prepared,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, Error> {
        let max_tokens = input.max_tokens;
        let mut device_cache = self
            .request
            .lock()
            .map_err(|e| Error::Inference(e.to_string()))?;
        let decoder = decoder::Decoder::load(self.source.as_ref()).map_err(Error::Inference)?;
        let hidden = self
            .embeddings(&decoder, &input, &mut device_cache.vision)
            .map_err(Error::Inference)?;
        let rows = input.prompt.ids.len();
        let mut session = decoder
            .session(
                &self.pool,
                &self.attention_pool,
                self.policy,
                rows,
                rows + max_tokens - 1,
                &mut device_cache.decoder,
            )
            .map_err(Error::Inference)?;
        let mut id = session
            .forward_top1(hidden, &input.prompt.positions)
            .map_err(Error::Inference)?;
        let mut ids = Vec::new();
        let mut stream = self.tokenizer.decode_stream(false);
        let mut emitted = String::new();
        let mut finish = Finish::Limit;
        let mut eos = false;
        for step in 0..max_tokens {
            if id == input::EOS {
                eos = true;
                finish = Finish::Eos;
                break;
            }
            // The checkpoint's LM head has padded vocabulary rows. A padded
            // ID has no tokenizer representation and must never be emitted.
            if self.tokenizer.id_to_token(id).is_none() {
                return Err(Error::Inference(format!(
                    "PaddleOCR-VL predicted unused token ID {id}"
                )));
            }
            ids.push(id);
            if let Some(chunk) = stream
                .step(id)
                .map_err(|e| Error::Inference(e.to_string()))?
            {
                emitted.push_str(&chunk);
                if sink.push_text(&chunk) == Flow::Stop {
                    finish = Finish::Cancelled;
                    break;
                }
            }
            if step + 1 < max_tokens {
                id = session
                    .step_top1(id, input.prompt.next_pos + step)
                    .map_err(Error::Inference)?;
            }
        }
        trace_ids(
            "paddleocr_vl.generated_ids",
            ids.iter().copied().chain(eos.then_some(input::EOS)),
        );
        // `false` preserves OTSL table tokens and <|LOC_…|> spotting tokens.
        let text = self
            .tokenizer
            .decode(&ids, false)
            .map_err(|e| Error::Inference(e.to_string()))?;
        if finish != Finish::Cancelled {
            let tail = text.strip_prefix(&emitted).ok_or_else(|| {
                Error::Inference("PaddleOCR-VL decode stream lost its text prefix".into())
            })?;
            if !tail.is_empty() && sink.push_text(tail) == Flow::Stop {
                finish = Finish::Cancelled;
            }
        }
        Ok(GeneratedText {
            text,
            token_ids: ids,
            finish,
        })
    }

    /// JEV scores labels from the same last-position logits used by the recognizer.
    pub(crate) fn score_labels(
        &self,
        image: Option<&RgbImage>,
        instruction: &str,
        system: &str,
        labels: &[char],
    ) -> Result<Vec<f32>, Error> {
        let input = self.prepare(image, instruction, Some(system), 1)?;
        let ids = labels
            .iter()
            .map(|label| {
                let encoded = self
                    .tokenizer
                    .encode(label.to_string(), false)
                    .map_err(|e| Error::Inference(e.to_string()))?;
                match encoded.get_ids() {
                    [id] => Ok(*id as usize),
                    _ => Err(Error::Inference(format!(
                        "PaddleOCR-VL label {label:?} is not a single token"
                    ))),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut device_cache = self
            .request
            .lock()
            .map_err(|e| Error::Inference(e.to_string()))?;
        let decoder = decoder::Decoder::load(self.source.as_ref()).map_err(Error::Inference)?;
        let hidden = self
            .embeddings(&decoder, &input, &mut device_cache.vision)
            .map_err(Error::Inference)?;
        let rows = input.prompt.ids.len();
        let logits = decoder
            .session(
                &self.pool,
                &self.attention_pool,
                self.policy,
                rows,
                rows,
                &mut device_cache.decoder,
            )
            .and_then(|mut session| session.forward(hidden, &input.prompt.positions))
            .map_err(Error::Inference)?;
        Ok(ids.into_iter().map(|id| logits[id]).collect())
    }

    fn prepare(
        &self,
        image: Option<&RgbImage>,
        instruction: &str,
        system: Option<&str>,
        max_tokens: usize,
    ) -> Result<Prepared, Error> {
        if max_tokens == 0 || max_tokens >= self.max_context {
            return Err(Error::Invalid(
                "PaddleOCR-VL max tokens must be positive and leave room for the prompt".into(),
            ));
        }
        let pixels = image
            .map(|image| input::preprocess(image, instruction == Task::Spotting.prompt()))
            .transpose()
            .map_err(Error::Invalid)?;
        let prompt = input::prompt(
            &self.tokenizer,
            instruction,
            system,
            pixels.as_ref().map(|(grid, _)| *grid),
        )
        .map_err(Error::Invalid)?;
        if prompt.ids.len() > self.max_context - max_tokens {
            return Err(Error::Invalid(format!(
                "PaddleOCR-VL prompt + max tokens exceeds --max-context {}",
                self.max_context
            )));
        }
        trace_ids("paddleocr_vl.prompt_ids", prompt.ids.iter().copied());
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("paddleocr_vl.positions") {
            let values: Vec<_> = prompt
                .positions
                .iter()
                .flatten()
                .map(|&pos| pos as f32)
                .collect();
            trace(
                "paddleocr_vl.positions",
                None,
                &[prompt.positions.len(), 3],
                &values,
            );
        }
        Ok(Prepared {
            prompt,
            pixels,
            max_tokens,
        })
    }

    fn embeddings(
        &self,
        decoder: &decoder::Decoder<'_>,
        request: &Prepared,
        device_cache: &mut vision::DeviceCache,
    ) -> Result<Vec<f32>, String> {
        let mut hidden = decoder.embed(&request.prompt.ids)?;
        if let Some(((grid, patches), offset)) =
            request.pixels.as_ref().zip(request.prompt.image_offset)
        {
            trace(
                "paddleocr_vl.pixels",
                None,
                &[grid.patches(), 3, input::PATCH, input::PATCH],
                patches,
            );
            let features = vision::Vision::load(self.source.as_ref())?.encode(
                &self.pool,
                &self.attention_pool,
                self.policy,
                *grid,
                patches,
                device_cache,
            )?;
            hidden[offset * HIDDEN..offset * HIDDEN + features.len()].copy_from_slice(&features);
        }
        trace(
            "paddleocr_vl.decoder_embed",
            None,
            &[request.prompt.ids.len(), HIDDEN],
            &hidden,
        );
        Ok(hidden)
    }
}

pub(crate) struct Prepared {
    prompt: input::Prompt,
    pixels: Option<(input::Grid, Vec<f32>)>,
    max_tokens: usize,
}

fn trace_ids(name: &str, ids: impl Iterator<Item = u32>) {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled(name) {
        let values: Vec<_> = ids.map(|x| x as f32).collect();
        trace(name, None, &[values.len()], &values);
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, ids);
}

fn trace(name: &str, layer: Option<usize>, dims: &[usize], values: &[f32]) {
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::checkpoint(name, layer, dims, values));
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, layer, dims, values);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{MetaValue, TensorInfo};

    struct Architecture(MetaValue);
    impl TensorSource for Architecture {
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
    fn archive_requires_explicit_architecture_and_model_metadata() {
        let load = |arch: &str| {
            Model::from_gguf(
                Box::new(Architecture(MetaValue::String(arch.into()))),
                1,
                512,
                ComputePolicy::Cpu,
            )
            .err()
            .unwrap()
        };
        assert!(load("qwen2vl").contains("general.architecture=paddleocr_vl"));
        assert!(load(ARCH).contains("paddleocr_vl.config"));
    }

    #[test]
    fn rejects_changed_contract_before_model_construction() {
        let mut contract: Value = serde_json::from_str(include_str!("contract.json")).unwrap();
        contract["config"]["rope_scaling"]["mrope_section"] = serde_json::json!([24, 16, 24]);
        let err = validate_contract(
            &contract["config"].to_string(),
            &contract["preprocessor"].to_string(),
            &contract["generation"].to_string(),
            TEMPLATE,
        )
        .unwrap_err();
        assert!(err.contains("config.rope_scaling.mrope_section"));
    }
}
