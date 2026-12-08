//! Baidu Unlimited-SVG, using the official single-image 2048px global recipe.
mod decoder;

use crate::compute::ComputePolicy;
use crate::format::ggufrs::{open_model_source, ComponentRole};
use crate::format::safetensors::SafetensorSource;
use crate::models::unlimited_ocr::decoder::{NUM_EXPERTS_PER_TOK, N_ROUTED_EXPERTS};
use crate::models::unlimited_ocr::vision::{letterbox, Vision};
use crate::{ComputePool, TensorSource};
use image::ImageDecoder;
use serde_json::{json, Value};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

pub const ARCH: &str = "unlimited-svg";
pub const MAX_CONTEXT: usize = 32768;
pub const MAX_NEW_TOKENS: usize = 30000;
const WEIGHT_FILE: &str = "model-00001-of-000001.safetensors";
const HIDDEN: usize = 1280;
const VOCAB: usize = 129280;
const BOS: u32 = 0;
const EOS: u32 = 1;
const IMAGE_TOKEN: u32 = 128815;
const IMAGE_SIDE: usize = 2048;
const GRID: usize = IMAGE_SIDE / 64;
const VISUAL_TOKENS: usize = GRID * (GRID + 1) + 1;
const PROMPT_TOKENS: usize = 1 + VISUAL_TOKENS + 2;

fn matches_config(config: &Value) -> bool {
    config["model_type"] == "deepseek_vl_v2"
        && config["architectures"][0] == "UnlimitedSVGForCausalLM"
}

pub fn matches_source(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(|value| value.to_string_val())
        == Some(ARCH)
}

pub fn matches_model(path: &Path) -> bool {
    if path.is_dir() {
        return std::fs::read(path.join("config.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .is_some_and(|config| matches_config(&config));
    }
    path.is_file()
        && open_model_source(path, ComponentRole::Llm)
            .is_ok_and(|source| matches_source(source.as_ref()))
}

fn validate_config(config: &Value) -> Result<(), String> {
    if !matches_config(config) {
        return Err("Unlimited-SVG config must explicitly name UnlimitedSVGForCausalLM".into());
    }
    let expected = json!({
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "bos_token_id": BOS,
        "eos_token_id": EOS,
        "first_k_dense_replace": 1,
        "intermediate_size": 6848,
        "moe_intermediate_size": 896,
        "n_group": 1,
        "topk_group": 1,
        "n_routed_experts": N_ROUTED_EXPERTS,
        "n_shared_experts": 2,
        "num_attention_heads": 10,
        "num_key_value_heads": 10,
        "num_experts_per_tok": NUM_EXPERTS_PER_TOK,
        "num_hidden_layers": 12,
        "topk_method": "greedy",
        "max_position_embeddings": MAX_CONTEXT,
        "use_mla": false,
        "lm_head": true
    });
    let defaults = json!({
        "rope_theta": 10000.0,
        "rope_scaling": null,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention_bias": false,
        "norm_topk_prob": false,
        "routed_scaling_factor": 1.0,
        "scoring_func": "softmax",
        "moe_layer_freq": 1,
        "pretraining_tp": 1,
        "tie_word_embeddings": false
    });
    for trunk in [config, &config["language_config"]] {
        for (key, value) in expected.as_object().unwrap() {
            if trunk[key] != *value {
                return Err(format!("Unlimited-SVG config requires {key}={value}"));
            }
        }
        for (key, value) in defaults.as_object().unwrap() {
            if trunk.get(key).is_some_and(|actual| {
                actual != value
                    && actual
                        .as_f64()
                        .zip(value.as_f64())
                        .is_none_or(|(a, b)| a != b)
            }) {
                return Err(format!("Unlimited-SVG config requires {key}={value}"));
            }
        }
    }
    if config["vision_config"]["model_name"] != "deeplip_b_l"
        || config["vision_config"]["image_size"] != 1024
        || config["projector_config"]["projector_type"] != "linear"
        || config["projector_config"]["input_dim"] != 2048
        || config["projector_config"]["n_embed"] != HIDDEN
    {
        return Err("Unlimited-SVG config requires the DeepEncoder and 2048→1280 projector".into());
    }
    Ok(())
}

fn prepare_tokens(tokenizer: &Tokenizer) -> Result<Vec<u32>, String> {
    if tokenizer.token_to_id("<｜begin▁of▁sentence｜>") != Some(BOS)
        || tokenizer.token_to_id("<｜end▁of▁sentence｜>") != Some(EOS)
        || tokenizer.token_to_id("<image>") != Some(IMAGE_TOKEN)
        || tokenizer
            .get_vocab(true)
            .values()
            .any(|&id| id as usize >= VOCAB)
    {
        return Err("Unlimited-SVG tokenizer has incompatible special tokens or vocabulary".into());
    }
    let suffix = tokenizer
        .encode(" SVG:", false)
        .map_err(|error| format!("Unlimited-SVG tokenizer: {error}"))?;
    if suffix.get_ids() != [125430, 28] {
        return Err("Unlimited-SVG tokenizer encodes the SVG prompt incorrectly".into());
    }
    let mut tokens = vec![BOS];
    tokens.extend(std::iter::repeat_n(IMAGE_TOKEN, VISUAL_TOKENS));
    tokens.extend_from_slice(suffix.get_ids());
    Ok(tokens)
}

pub(crate) fn prepare_image(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let (format, image) = (|| {
        let reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        let format = reader.format();
        let mut decoder = reader.into_decoder()?;
        let orientation = decoder.orientation()?;
        let mut image = image::DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        Ok::<_, image::ImageError>((format, image))
    })()
    .map_err(|e| format!("Read Unlimited-SVG input image: {e}"))?;
    if image.width() == 0 || image.height() == 0 {
        return Err("Unlimited-SVG requires a nonempty image".into());
    }
    // The PNG IHDR bit depth and color type follow its two 32-bit dimensions.
    let png16_color_type = match (format, bytes.get(24..26)) {
        (Some(image::ImageFormat::Png), Some([16, color_type])) => Some(*color_type),
        _ => None,
    };
    let rgb = if let Some(color_type) = png16_color_type {
        const GRAYSCALE: u8 = 0;
        const TRUECOLOR: u8 = 2;
        let transparency = if color_type == TRUECOLOR {
            png_rgb_transparency(bytes)
        } else {
            None
        };
        let rgba = image.into_rgba16();
        image::RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let [r, g, b, a] = rgba[(x, y)].0;
            // Pillow clamps integer grayscale and strips the low byte from other 16-bit PNG samples.
            let rgb = if color_type == GRAYSCALE {
                [r.min(255) as u8; 3]
            } else {
                [r, g, b].map(|sample| (sample >> 8) as u8)
            };
            let alpha = if color_type == TRUECOLOR {
                u8::from(transparency != Some(rgb)) * 255
            } else {
                (a >> 8) as u8
            };
            composite_white(rgb, alpha)
        })
    } else if image.color().has_alpha() {
        let rgba = image.into_rgba8();
        image::RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let [r, g, b, a] = rgba[(x, y)].0;
            composite_white([r, g, b], a)
        })
    } else {
        image.into_rgb8()
    };
    letterbox(rgb, IMAGE_SIDE)
}

fn composite_white(rgb: [u8; 3], alpha: u8) -> image::Rgb<u8> {
    let a = u32::from(alpha);
    image::Rgb(rgb.map(|sample| ((u32::from(sample) * a + 255 * (255 - a) + 127) / 255) as u8))
}

fn png_rgb_transparency(bytes: &[u8]) -> Option<[u8; 3]> {
    let mut chunks = bytes.get(8..)?;
    while let Some(header) = chunks.get(..8) {
        let size = u32::from_be_bytes(header[..4].try_into().ok()?) as usize;
        let (chunk, rest) = chunks.split_at_checked(size.checked_add(12)?)?;
        match &header[4..] {
            // Pillow casts the key to RGB8 before comparing it with the decoded pixels.
            b"tRNS" if size == 6 => return Some([chunk[9], chunk[11], chunk[13]]),
            b"IDAT" => break,
            _ => chunks = rest,
        }
    }
    None
}

pub struct Model {
    source: Box<dyn TensorSource>,
    tokenizer: Tokenizer,
    ids: Vec<u32>,
    pool: Arc<ComputePool>,
    max_context: usize,
    policy: ComputePolicy,
}

impl Model {
    pub fn load(
        path: &Path,
        threads: usize,
        max_context: usize,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        let minimum = PROMPT_TOKENS + 1;
        if !(minimum..=MAX_CONTEXT).contains(&max_context) {
            return Err(format!(
                "Unlimited-SVG --max-context must be in {minimum}..={MAX_CONTEXT}"
            ));
        }
        policy.check_build()?;
        if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
            return Err("Unlimited-SVG strict Vulkan cannot be combined with RMI_SCALAR".into());
        }
        let (source, tokenizer): (Box<dyn TensorSource>, _) = if path.is_dir() {
            let config = std::fs::read(path.join("config.json"))
                .map_err(|e| format!("Read Unlimited-SVG config: {e}"))?;
            validate_config(
                &serde_json::from_slice(&config)
                    .map_err(|e| format!("Unlimited-SVG config: {e}"))?,
            )?;
            let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
                .map_err(|e| format!("Unlimited-SVG tokenizer: {e}"))?;
            (
                Box::new(SafetensorSource::open(&[path.join(WEIGHT_FILE)])?),
                tokenizer,
            )
        } else {
            let source = open_model_source(path, ComponentRole::Llm).map_err(|e| e.to_string())?;
            if !matches_source(source.as_ref()) {
                return Err("Expected explicit unlimited-svg GGUF architecture".into());
            }
            let text = |key| {
                source
                    .metadata(key)
                    .and_then(|v| v.to_string_val())
                    .ok_or_else(|| format!("Missing Unlimited-SVG GGUF metadata {key}"))
            };
            let config = serde_json::from_str(text("unlimited_svg.config")?)
                .map_err(|e| format!("Unlimited-SVG config: {e}"))?;
            validate_config(&config)?;
            let tokenizer = Tokenizer::from_bytes(text("unlimited_svg.tokenizer_json")?.as_bytes())
                .map_err(|e| format!("Unlimited-SVG tokenizer: {e}"))?;
            (source, tokenizer)
        };
        let ids = prepare_tokens(&tokenizer)?;
        // Resolve the entire tensor contract before an HTTP backend advertises readiness.
        Vision::load_at(source.as_ref(), IMAGE_SIDE)?;
        decoder::Decoder::load(source.as_ref())?;
        Ok(Self {
            source,
            tokenizer,
            ids,
            pool: Arc::new(ComputePool::new(threads)),
            max_context,
            policy,
        })
    }

    pub(crate) fn token_budget(&self, requested: Option<usize>) -> Result<usize, String> {
        let maximum = (self.max_context - self.ids.len()).min(MAX_NEW_TOKENS);
        let requested = requested.unwrap_or(maximum);
        if !(1..=maximum).contains(&requested) {
            return Err(format!(
                "Unlimited-SVG max_tokens must be in 1..={maximum} for this context"
            ));
        }
        Ok(requested)
    }

    pub(crate) fn generate(&self, pixels: &[f32], max_tokens: usize) -> Result<String, String> {
        self.token_budget(Some(max_tokens))?;
        trace("usvg.pixels", None, &[IMAGE_SIDE, IMAGE_SIDE, 3], pixels);
        trace_ids("usvg.prompt", &self.ids);
        let decoder = decoder::Decoder::load(self.source.as_ref())?;
        let vision = Vision::load_at(self.source.as_ref(), IMAGE_SIDE)?;
        let mut hidden = vec![0.0; self.ids.len() * HIDDEN];
        for (index, &token) in self.ids.iter().enumerate() {
            if token != IMAGE_TOKEN {
                decoder
                    .embedding
                    .embedding_lookup(token, &mut hidden[index * HIDDEN..(index + 1) * HIDDEN])?;
            }
        }
        let generated = self.generate_tokens(&decoder, &vision, pixels, hidden, max_tokens)?;
        trace_ids("usvg.generated", &generated);
        self.tokenizer
            .decode(&generated, false)
            .map_err(|e| format!("Unlimited-SVG decode: {e}"))
    }

    fn generate_tokens(
        &self,
        decoder: &decoder::Decoder<'_>,
        vision: &Vision<'_>,
        pixels: &[f32],
        mut hidden: Vec<f32>,
        max_tokens: usize,
    ) -> Result<Vec<u32>, String> {
        #[cfg(feature = "vulkan")]
        if !crate::ops::scalar_mode() {
            if let Some(context) = self.policy.context().map_err(|e| e.to_string())? {
                let trace_compute = std::env::var_os("RMI_COMPUTE_TRACE").is_some();
                let mut started = std::time::Instant::now();
                let mut counters = context.compute_stats();
                let mut measure = |stage: &str| {
                    if trace_compute {
                        let current = context.compute_stats();
                        eprintln!(
                            "Unlimited-SVG Vulkan {stage} elapsed_ms={} {:?}",
                            started.elapsed().as_millis(),
                            current.since(counters),
                        );
                        counters = current;
                        started = std::time::Instant::now();
                    }
                };
                let session = self
                    .policy
                    .context_with(|| {
                        let vision = crate::models::unlimited_ocr::vision::DeviceVision::new(
                            vision, context,
                        )
                        .map_err(|e| format!("Unlimited-SVG Vulkan vision setup: {e}"))?;
                        let decoder = decoder::DeviceDecoder::new(
                            decoder,
                            context,
                            self.ids.len() + max_tokens - 1,
                            self.ids.len(),
                        )
                        .map_err(|e| format!("Unlimited-SVG Vulkan decoder setup: {e}"))?;
                        Ok((vision, decoder))
                    })
                    .map_err(|e| e.to_string())?;
                if let Some((device_vision, device_decoder)) = session {
                    measure("setup");
                    let visual = device_vision
                        .encode(pixels)
                        .map_err(|e| format!("Unlimited-SVG Vulkan vision: {e}"))?;
                    measure("vision");
                    let generated = device_decoder
                        .generate(decoder, &hidden, visual, max_tokens)
                        .map_err(|e| format!("Unlimited-SVG Vulkan decoder: {e}"))?;
                    measure("decoder");
                    return Ok(generated);
                }
            }
        }
        self.policy.trace(
            "unlimited-svg",
            crate::compute::UsedBackend::Cpu,
            self.ids.len(),
        );
        let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
        let visual = vision.encode(&self.pool, pixels)?;
        if visual.len() != VISUAL_TOKENS * HIDDEN {
            return Err("Unlimited-SVG visual embedding/token count mismatch".into());
        }
        hidden[HIDDEN..HIDDEN + visual.len()].copy_from_slice(&visual);
        let mut executor =
            decoder.executor(ComputePolicy::Cpu, self.ids.len(), Arc::clone(&self.pool))?;
        decoder.generate(&self.pool, &mut executor, hidden, max_tokens)
    }
}

pub(crate) fn extract_svg(text: &str) -> Result<&str, String> {
    let (start, _) = text
        .match_indices("<svg")
        .find(|(i, _)| {
            text.as_bytes()
                .get(i + 4)
                .is_some_and(|c| c.is_ascii_whitespace() || matches!(c, b'>' | b'/'))
        })
        .ok_or("Unlimited-SVG output has no SVG root")?;
    let text = &text[start..];
    let mut reader = xml::EventReader::new(Cursor::new(text.as_bytes()));
    let mut depth = 0;
    loop {
        use xml::reader::XmlEvent;
        match reader
            .next()
            .map_err(|e| format!("Incomplete or invalid Unlimited-SVG output: {e}"))?
        {
            XmlEvent::StartElement { .. } => depth += 1,
            XmlEvent::EndElement { .. } => {
                depth -= 1;
                if depth == 0 {
                    return text
                        .get(..reader.source().position() as usize)
                        .ok_or_else(|| "Invalid Unlimited-SVG root boundary".into());
                }
            }
            XmlEvent::EndDocument => return Err("Incomplete Unlimited-SVG output".into()),
            _ => {}
        }
    }
}

fn trace(name: &str, layer: Option<usize>, shape: &[usize], values: &[f32]) {
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::checkpoint(name, layer, shape, values));
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, layer, shape, values);
}

fn trace_ids(name: &str, ids: &[u32]) {
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::token_ids(name, ids));
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, ids);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_one_complete_svg_including_nested_elements() {
        let nested = r#"<svg xmlns="http://www.w3.org/2000/svg"><svg/><text>中文</text><!-- </svg> --></svg>"#;
        let text = format!("prefix <svg-example> ```svg\n{nested}\n``` suffix");
        assert_eq!(extract_svg(&text).unwrap(), nested);
        assert_eq!(extract_svg("<svg/> text").unwrap(), "<svg/>");
        assert!(extract_svg("<svg><path></svg>").is_err());
        assert!(extract_svg("<svg><g/>").is_err());
    }

    #[test]
    fn svg_dispatch_distinguishes_other_deepseek_vl_v2_models() {
        assert!(!matches_config(
            &json!({"model_type":"deepseek_vl_v2","architectures":["DeepseekOCRForCausalLM"]})
        ));
        assert_eq!(VISUAL_TOKENS, 1057);
    }

    #[test]
    fn decodes_16_bit_png_samples_like_pillow() {
        use base64::{engine::general_purpose::STANDARD, Engine as _};
        use image::{DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgba};

        let check = |bytes: &[u8], expected: [u8; 3]| {
            let expected = expected.map(|sample| {
                half::bf16::from_f32((f32::from(sample) / 255.0 - 0.5) / 0.5).to_f32()
            });
            assert_eq!(&prepare_image(bytes).unwrap()[..3], &expected);
        };
        for (image, expected) in [
            (
                DynamicImage::ImageLuma16(ImageBuffer::from_pixel(1, 1, Luma([128]))),
                [128; 3],
            ),
            (
                DynamicImage::ImageRgb16(ImageBuffer::from_pixel(1, 1, Rgb([255, 33023, 65535]))),
                [0, 128, 255],
            ),
            (
                DynamicImage::ImageLumaA16(ImageBuffer::from_pixel(1, 1, LumaA([255, 33023]))),
                [127; 3],
            ),
            (
                DynamicImage::ImageRgba16(ImageBuffer::from_pixel(
                    1,
                    1,
                    Rgba([255, 33023, 65534, 33023]),
                )),
                [127, 191, 255],
            ),
        ] {
            let mut bytes = Cursor::new(Vec::new());
            image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
            check(bytes.get_ref(), expected);
        }
        // RGB16 sample [255, 33023, 65534] matches the tRNS key only after Pillow converts to RGB8.
        let keyed = STANDARD
            .decode(concat!(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAIAAADA54+dAAAABnRSTlMBAICA//8XsGtw",
                "AAAAD0lEQVR4nGNg+N/w//8/AAz7BHwnQQj7AAAAAElFTkSuQmCC",
            ))
            .unwrap();
        check(&keyed, [255; 3]);
    }

    #[test]
    fn composites_white_and_matches_the_official_bf16_pixels() {
        use sha2::{Digest, Sha256};

        let rgba = image::RgbaImage::from_fn(23, 17, |x, y| {
            image::Rgba([
                (x * 11) as u8,
                (y * 15) as u8,
                (x * 7 + y * 13) as u8,
                (x * 19 + y * 23) as u8,
            ])
        });
        let mut bytes = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let mut digest = Sha256::new();
        for value in prepare_image(bytes.get_ref()).unwrap() {
            digest.update(value.to_le_bytes());
        }
        // Pillow alpha_composite + ImageOps.pad, then PyTorch BF16 normalization.
        assert_eq!(
            format!("{:x}", digest.finalize()),
            "dd8e824843d1289241f7e0d726450f5be19ababc5407c2ab068f0c700d3b41e4"
        );
    }
}
