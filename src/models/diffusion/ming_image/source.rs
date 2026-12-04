use super::text::Bf16Source;
use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
use crate::format::{
    ggufrs::{open_model_source, ComponentRole},
    safetensors::SafetensorSource,
};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

pub fn is_arch(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        == Some("ming_image")
}

pub fn is_checkpoint_directory(path: &Path) -> bool {
    path.is_dir()
        && ["config.json", "mllm/config.json"].iter().any(|file| {
            config(path, file).is_ok_and(|c| c["model_type"] == "bailingmm_moe_v2_lite")
        })
}

pub(super) struct Sources {
    pub(super) mllm: Component,
    pub(super) connector: Bf16Source<Component>,
    pub(super) mlp: Bf16Source<Component>,
    pub(super) transformer: Component,
    pub(super) vae: Component,
}

pub(super) struct Component {
    source: Arc<dyn TensorSource>,
    prefix: Option<&'static str>,
}

impl TensorSource for Component {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.source.metadata(key)
    }
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        match self.prefix {
            Some(component) => self.source.tensor_info(&format!("{component}.{name}")),
            None => self.source.tensor_info(name),
        }
    }
    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        match self.prefix {
            Some(component) => self.source.tensor_slice(&format!("{component}.{name}")),
            None => self.source.tensor_slice(name),
        }
    }
}

impl Sources {
    pub(super) fn open(
        path: &Path,
        source: Option<Box<dyn TensorSource>>,
    ) -> Result<(Self, Tokenizer), String> {
        let ([mllm, connector, mlp, transformer, vae], tokenizer) = if source.is_none()
            && path.is_dir()
        {
            validate_configs(path)?;
            let tokenizer = fs::read(path.join("mllm/tokenizer.json"))
                .map_err(|e| format!("Read Ming Image mllm/tokenizer.json: {e}"))?;
            let native = |name: &str, stem| -> Result<_, String> {
                Ok(Component {
                    source: Arc::new(open_shards(&path.join(name), stem)?),
                    prefix: None,
                })
            };
            let components = [
                native("mllm", "model")?,
                native("connector", "model")?,
                native("mlp", "model")?,
                native("transformer", "diffusion_pytorch_model")?,
                native("vae", "diffusion_pytorch_model")?,
            ];
            (components, tokenizer)
        } else {
            let source = match source {
                Some(source) => source,
                None => open_model_source(path, ComponentRole::Llm).map_err(|e| e.to_string())?,
            };
            if !is_arch(source.as_ref())
                || source
                    .metadata("ming_image.contract")
                    .and_then(MetaValue::to_u64)
                    != Some(1)
            {
                return Err("Expected a Ming Image Design GGUF with ming_image.contract=1".into());
            }
            let tokenizer = source
                .metadata("ming_image.tokenizer_json")
                .and_then(MetaValue::to_string_val)
                .ok_or("Ming Image GGUF needs ming_image.tokenizer_json")?
                .as_bytes()
                .to_vec();
            let source: Arc<dyn TensorSource> = Arc::from(source);
            let components =
                ["mllm", "connector", "mlp", "transformer", "vae"].map(|prefix| Component {
                    source: Arc::clone(&source),
                    prefix: Some(prefix),
                });
            (components, tokenizer)
        };
        let tokenizer = Tokenizer::from_bytes(tokenizer)
            .map_err(|e| format!("Invalid Ming Image tokenizer: {e}"))?;
        Ok((
            Self {
                mllm,
                connector: Bf16Source::connector(connector)?,
                mlp: Bf16Source::conditioning(mlp)?,
                transformer,
                vae,
            },
            tokenizer,
        ))
    }
}

pub(super) fn linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
    biased: bool,
) -> Result<crate::ops::nn::Linear<'a>, String> {
    use crate::core::tensor::{load_f32_tensor, require_tensor_type, GGMLType};
    use crate::ops::{kernel::Weight, nn::Linear};

    let weight = format!("{name}.weight");
    let bias = biased.then(|| format!("{name}.bias"));
    if source
        .tensor_info(&weight)
        .is_some_and(|info| info.ggml_type == GGMLType::F32)
    {
        require_tensor_type(
            source,
            &weight,
            &[input as u64, output as u64],
            &[GGMLType::F32],
        )?;
        let weights = Weight::from_f32_bytes(
            source
                .tensor_slice(&weight)
                .ok_or_else(|| format!("Missing {weight} data"))?,
            input,
            output,
        )
        .ok_or_else(|| format!("Invalid {weight} size"))?;
        let bias = bias
            .as_deref()
            .map(|name| load_f32_tensor(source, name, &[output as u64]))
            .transpose()?;
        Linear::from_weight(weights, bias)
    } else {
        Linear::from_source(source, &weight, bias.as_deref(), input, output)
    }
}

fn config(root: &Path, name: &str) -> Result<Value, String> {
    let path = root.join(name);
    let data = fs::read(&path).map_err(|e| format!("Read Ming Image {}: {e}", path.display()))?;
    serde_json::from_slice(&data).map_err(|e| format!("Parse Ming Image {}: {e}", path.display()))
}

fn validate_configs(root: &Path) -> Result<(), String> {
    for (name, checks) in [
        (
            "mllm/config.json",
            json!({
                "model_type": "bailingmm_moe_v2_lite", "mlp_depth": 2,
                "llm_config": {
                    "model_type": "bailing_moe_v2", "hidden_size": 2048, "num_hidden_layers": 20,
                    "vocab_size": 157184, "num_attention_heads": 16, "num_key_value_heads": 4,
                    "head_dim": 128, "intermediate_size": 5120, "moe_intermediate_size": 512,
                    "use_qkv_bias": false, "use_sliding_window": false, "rms_norm_eps": 1e-6,
                    "hidden_act": "silu", "use_expert_bias": true, "norm_topk_prob": true,
                    "routed_scaling_factor": 2.5, "max_position_embeddings": 32768,
                    "num_experts": 256, "num_shared_experts": 1, "num_experts_per_tok": 8,
                    "n_group": 8, "topk_group": 4, "first_k_dense_replace": 1,
                    "router_type": "MultiRouter", "partial_rotary_factor": 0.5,
                    "rope_theta": 600000, "rope_scaling": {"type": "video_rope"},
                    "image_patch_token": 157157, "spatial_merge_size": 2,
                },
                "vision_config": {
                    "model_type": "qwen2_5_vit", "hidden_size": 1280, "intermediate_size": 3456,
                    "depth": 32, "in_channels": 3, "hidden_act": "silu", "num_heads": 16, "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2,
                    "out_hidden_size": 8192, "fullatt_block_indexes": [7, 15, 23, 31],
                },
            }),
        ),
        (
            "mllm/preprocessor_config.json",
            json!({
                "image_processor_type": "BailingMM2ImageProcessor",
                "min_pixels": 451584, "max_pixels": 451584,
                "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
            }),
        ),
        (
            "connector/config.json",
            json!({
                "model_type": "qwen2", "hidden_size": 1536, "num_hidden_layers": super::text::CONNECTOR_LAYERS,
                "intermediate_size": 8960, "num_attention_heads": 12, "num_key_value_heads": 2,
                "use_sliding_window": false, "rope_theta": 1000000.0, "rope_scaling": null,
                "hidden_act": "silu", "rms_norm_eps": 1e-6,
            }),
        ),
        (
            "mlp/config.json",
            json!({
                "use_identity_mlp": true, "use_vlm_directvlm_condition": true, "use_learnable_token_condition": true,
                "diffusion_c_input_dim": 2560, "text_encoder_norm": false, "connector_norm": false,
                "img_gen_scales": [16], "selected_hidden_states_layers": [5, 12, 20], "diffusion_inner_dim": 3840,
            }),
        ),
        (
            "transformer/config.json",
            json!({
                "_class_name": "DiffusionTransformer", "all_patch_size": [2], "all_f_patch_size": [1],
                "dim": 3840, "n_layers": 30, "n_refiner_layers": 2, "n_heads": 30, "n_kv_heads": 30,
                "axes_dims": [32, 48, 48], "axes_lens": [20480, 512, 512], "alignment_padding_mode": "zero_masked",
                "multi_frame_output": false, "rope_theta": 256.0, "in_channels": 16, "cap_feat_dim": 2560,
                "norm_eps": 1e-5, "qk_norm": true, "t_scale": 1000.0,
            }),
        ),
        (
            "vae/config.json",
            json!({
                "_class_name": "AutoencoderKLQwenImage", "input_channels": 4, "z_dim": 16,
                "base_dim": 96, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 2,
                "temperal_downsample": [false, true, true], "scaling_factor": 8.0064, "shift_factor": 0.0,
                "attn_scales": [], "latents_mean": null, "latents_std": null,
            }),
        ),
        (
            "scheduler/scheduler_config.json",
            json!({
                "_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000, "shift": 6.0, "use_dynamic_shifting": false,
            }),
        ),
    ] {
        let actual = config(root, name)?;
        let supported_attention = match name {
            "mllm/config.json" => actual
                .pointer("/vision_config/window_size")
                .is_none_or(|size| size.as_u64() == Some(super::vision::WINDOW_SIZE as u64)),
            "connector/config.json" => actual.get("layer_types").is_none_or(|types| {
                types.is_null()
                    || types.as_array().is_some_and(|layers| {
                        layers.len() == super::text::CONNECTOR_LAYERS
                            && layers.iter().all(|layer| layer == "full_attention")
                    })
            }),
            _ => true,
        };
        if !supported_attention || !matches_config(&actual, &checks) {
            return Err(format!(
                "Unsupported Ming Image component contract in {name}"
            ));
        }
    }
    Ok(())
}

fn matches_config(actual: &Value, expected: &Value) -> bool {
    match expected {
        Value::Object(object) => object.iter().all(|(key, value)| {
            actual
                .get(key)
                .is_some_and(|actual| matches_config(actual, value))
        }),
        Value::Number(_) => actual.as_f64() == expected.as_f64(),
        _ => actual == expected,
    }
}

fn open_shards(directory: &Path, stem: &str) -> Result<SafetensorSource, String> {
    let index_name = format!("{stem}.safetensors.index.json");
    if !directory.join(&index_name).is_file() {
        return SafetensorSource::open(&[directory.join(format!("{stem}.safetensors"))]);
    }
    let index = config(directory, &index_name)?;
    let mapping = index["weight_map"]
        .as_object()
        .ok_or("Missing weight_map in Ming Image index")?;
    let files = mapping
        .values()
        .map(|value| {
            let file = value.as_str().ok_or("Invalid Ming Image shard name")?;
            if !file.ends_with(".safetensors") || file.contains(['/', '\\']) {
                return Err("Invalid Ming Image shard path");
            }
            Ok(directory.join(file))
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    let source = SafetensorSource::open(&files.into_iter().collect::<Vec<_>>())?;
    if source.len() != mapping.len()
        || mapping
            .keys()
            .any(|name| source.tensor_info(name).is_none())
    {
        return Err(format!(
            "Ming Image shards do not match {}",
            directory.join(index_name).display()
        ));
    }
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_conditioning_sources_cast_float_and_keep_packed_weights() {
        use crate::core::tensor::GGMLType;
        use crate::format::ggufrs::test_support::{write_test_gguf, SourceTensor};

        let path =
            std::env::temp_dir().join(format!("rmi-ming-sources-{}.gguf", std::process::id()));
        let tokenizer =
            json!({"model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}});
        let packed = vec![0; 34];
        write_test_gguf(
            &path,
            &[
                (
                    "general.architecture".into(),
                    MetaValue::String("ming_image".into()),
                ),
                ("ming_image.contract".into(), MetaValue::Uint32(1)),
                (
                    "ming_image.tokenizer_json".into(),
                    MetaValue::String(tokenizer.to_string()),
                ),
            ],
            &[
                SourceTensor {
                    name: "connector.model.norm.weight",
                    dims: vec![1],
                    ggml_type: GGMLType::F32,
                    bytes: 1.5_f32.to_le_bytes().to_vec(),
                },
                SourceTensor {
                    name: "mlp.proj_in.weight",
                    dims: vec![32, 1],
                    ggml_type: GGMLType::Q8_0,
                    bytes: packed.clone(),
                },
            ],
        );
        let source = open_model_source(&path, ComponentRole::Llm).unwrap();
        let (sources, _) = Sources::open(&path.with_extension("missing"), Some(source)).unwrap();
        let norm = "model.norm.weight";
        assert_eq!(
            sources.connector.tensor_info(norm).unwrap().ggml_type,
            GGMLType::BF16
        );
        assert_eq!(
            sources.connector.tensor_slice(norm),
            Some(&0x3fc0_u16.to_le_bytes()[..])
        );
        assert_eq!(
            sources.mlp.tensor_info("proj_in.weight").unwrap().ggml_type,
            GGMLType::Q8_0
        );
        assert_eq!(
            sources.mlp.tensor_slice("proj_in.weight"),
            Some(packed.as_slice())
        );
        drop(sources);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn requires_nested_model_contract_fields() {
        let supported = json!({"head_dim":128,"rope":{"type":"video_rope","factor":0.5}});
        assert!(matches_config(
            &supported,
            &json!({"head_dim":128.0,"rope":{"type":"video_rope"}})
        ));
        assert!(!matches_config(
            &supported,
            &json!({"rope":{"type":"mrope"}})
        ));
    }
}
