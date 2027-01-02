mod generation;
mod multimodal;
mod qwen3;
pub mod runtime;
mod template_cli;
mod tts_bridge;
mod vision;

pub use crate::models::template_text::text_arch;
pub use generation::*;
pub use multimodal::*;
pub use qwen3::{
    run_chat_runtime, run_chat_runtime_with_options, run_hunyuan_inference, run_qwen3_inference,
};
pub use runtime::{build_text_runtime, is_template_text_arch, RuntimeOptions};
pub(crate) use template_cli::{apply_ranked_sampling, cli_generation_request};
pub use template_cli::{
    run_template_text_cli, validate_direct_sampling, validate_template_text_options,
};
pub use tts_bridge::*;
pub use vision::*;

#[cfg(test)]
mod tests {
    use super::generation::uses_llama_trunk;
    use super::multimodal::run_multimodal;
    use super::vision::{
        build_qwen3_media_positions, inject_qwen_media_embeddings, inject_vision_embeddings,
        validate_single_qwen_media,
    };
    use crate::app::cli::CliOptions;
    use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
    use crate::models::qwen35::{Qwen35Config, Qwen35Model};
    use crate::ops::kernel::{QuantizedTensor, Weight};
    use std::path::Path;

    fn qwen35_embedding_model() -> Qwen35Model<'static> {
        let mut tok_embd = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            n_in: 0,
            n_out: 0,
        });
        tok_embd.n_in = 2;
        tok_embd.n_out = 3;
        let mut output_weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: Vec::new(),
            n_in: 0,
            n_out: 0,
        });
        output_weight.n_in = 2;
        output_weight.n_out = 3;
        Qwen35Model {
            interleaved_mrope: false,
            config: Qwen35Config {
                n_nextn: 0,
                n_embd: 2,
                n_layer: 0,
                n_head: 1,
                n_head_kv: 1,
                n_ff: 2,
                n_ctx: 4,
                vocab_size: 3,
                rope_freq_base: 1.0,
                norm_eps: 0.0,
                rope_dimension_count: 2,
                rope_dimension_sections: [0; 4],
                ssm_d_conv: 1,
                ssm_d_state: 1,
                ssm_n_group: 1,
                ssm_dt_rank: 1,
                ssm_d_inner: 1,
                full_attention_interval: 1,
                is_recurrent: Vec::new(),
                key_length: 2,
                value_length: 2,
                bidirectional: false,
                moe: None,
                qwen4: None,
            },
            tok_embd,
            output_norm: vec![1.0; 2],
            output_weight,
            layers: Vec::new(),
            mtp: None,
            qwen4_mtp: None,
            qwen4: None,
            cls_score: None,
            cls_score_bias: Vec::new(),
            #[cfg(feature = "vulkan")]
            tiled_q8_prefill: false,
            #[cfg(feature = "vulkan")]
            gpu: None,
            #[cfg(feature = "vulkan")]
            mapped_file: None,
        }
    }

    struct ArchSource(MetaValue);

    impl TensorSource for ArchSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            (key == "general.architecture").then_some(&self.0)
        }

        fn tensor_info(&self, _name: &str) -> Option<&TensorInfo> {
            None
        }

        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn k2_horizon_uses_llama_trunk() {
        assert!(uses_llama_trunk("k2-horizon"));
    }

    #[test]
    fn gemma4_cli_rejects_nonzero_temperature() {
        let source = ArchSource(MetaValue::String("gemma4".into()));
        let error = run_multimodal(
            &source,
            Path::new("missing.gguf"),
            None,
            None,
            None,
            "hello",
            1,
            0.1,
            1,
            crate::core::prefill::DEFAULT_PREFILL_BATCH_SIZE,
            CliOptions::DEFAULT_MAX_CONTEXT,
            1.0,
            &crate::prompt::jinja::Options::default(),
            None,
        )
        .unwrap_err();
        assert!(error.contains("--temp"), "{error}");
    }

    #[test]
    fn qwen_media_positions_expand_grid_rows_and_audio_rows() {
        // The official processor advances all three axes for text.
        assert_eq!(
            build_qwen3_media_positions(&[10, 99, 99, 99, 99, 11], 99, &[(2, 2)]).unwrap(),
            vec![
                [0, 0, 0, 0],
                [1, 1, 1, 0],
                [1, 1, 2, 0],
                [1, 2, 1, 0],
                [1, 2, 2, 0],
                [3, 3, 3, 0]
            ]
        );
        // Audio and text both advance all axes.
        assert_eq!(
            build_qwen3_media_positions(&[10, 99, 99, 11], 99, &[]).unwrap(),
            vec![[0, 0, 0, 0], [1, 1, 1, 0], [2, 2, 2, 0], [3, 3, 3, 0]]
        );
        assert!(build_qwen3_media_positions(&[99, 99], 99, &[(1, 1)]).is_err());
    }

    #[test]
    fn qwen_multimodal_generation_rejects_combined_media() {
        assert!(validate_single_qwen_media(true, false, false).is_ok());
        assert!(validate_single_qwen_media(false, true, true).is_err());
    }

    #[test]
    fn qwen_media_injection_preserves_deepstack_layer_and_prompt_order() {
        let tokens = [1, 99, 2, 99];
        let mut embeddings = vec![0.0; tokens.len() * 2];
        let media = [10.0, 11.0, 20.0, 21.0];
        let media_deepstack = [
            100.0, 101.0, 200.0, 201.0, // layer 0 media rows
            300.0, 301.0, 400.0, 401.0, // layer 1 media rows
        ];

        let deepstack =
            inject_qwen_media_embeddings(&tokens, 99, &mut embeddings, &media, &media_deepstack, 2)
                .unwrap();

        assert_eq!(embeddings, [0.0, 0.0, 10.0, 11.0, 0.0, 0.0, 20.0, 21.0]);
        assert_eq!(
            deepstack,
            [
                0.0, 0.0, 100.0, 101.0, 0.0, 0.0, 200.0, 201.0, // layer 0
                0.0, 0.0, 300.0, 301.0, 0.0, 0.0, 400.0, 401.0, // layer 1
            ]
        );
    }

    #[test]
    fn inject_vision_embeddings_preserves_text_and_image_row_order() {
        let model = qwen35_embedding_model();

        assert_eq!(
            inject_vision_embeddings(&model, &[0, 99, 1], Some(99), &[9.0, 8.0], 1, 2).unwrap(),
            [0.0, 1.0, 9.0, 8.0, 2.0, 3.0]
        );
    }

    #[test]
    fn inject_vision_embeddings_rejects_invalid_rows() {
        let model = qwen35_embedding_model();

        assert!(inject_vision_embeddings(&model, &[-1], None, &[], 0, 2).is_err());
        assert!(inject_vision_embeddings(&model, &[99], Some(99), &[1.0], 1, 1).is_err());
    }

    /// The device tower's embeddings must not change what the text tower
    /// says (TODO-058, step 2).
    ///
    /// The device path is held to an error bound *and* to behavioural
    /// equivalence: the vision embeddings may differ in the last bits, but
    /// the text tower has to pick the same token. This runs the text tower
    /// on the host with the host's embeddings and with the device's, and
    /// compares the two answers.
    ///
    /// The text tower stays on the host on purpose: this box cannot run
    /// the Qwen3.5 decoder on the device (the F64 softmax contract fails
    /// on this iGPU), and the question here is what the *vision* side
    /// does to the answer.
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires the real Qwen3.5 model and mmproj, and a hardware Vulkan device"]
    fn qwen35_vision_device_embeddings_keep_the_text_tower_answer() {
        use crate::app::media::MediaKind;
        use crate::compute::ComputePolicy;
        use crate::core::thread_pool::ComputePool;
        use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
        use crate::models::hybrid::HybridTextModel;
        use crate::models::qwen35::build_qwen35_positions;
        use crate::models::qwen35::trunk::HybridSession;
        use crate::models::qwen35::vision::{qwen_smart_resize, VisionEncoder, VisionScratchpad};
        use crate::prompt::{append_qwen_assistant_prefix, append_qwen_message_tokens};
        use std::sync::Arc;

        crate::ops::enable_gpu();

        let model_path = std::env::var("RMI_QWEN35_MODEL").expect("set RMI_QWEN35_MODEL");
        let mmproj_path = std::env::var("RMI_QWEN35_MMPROJ").expect("set RMI_QWEN35_MMPROJ");
        let llm_source: Arc<dyn crate::core::tensor::TensorSource> =
            Arc::new(crate::GGUFLoader::from_file(&model_path).expect("open the model"));
        let mmproj: Arc<dyn crate::core::tensor::TensorSource> =
            Arc::new(crate::GGUFLoader::from_file(&mmproj_path).expect("open the mmproj"));
        let pool = Arc::new(ComputePool::new(4));
        let mut encoder = VisionEncoder::from_source(mmproj.as_ref(), Arc::clone(&pool)).unwrap();
        encoder.precompute();

        // A deterministic gradient at the model's own resolution.
        let width = encoder.config.image_size;
        let height = encoder.config.image_size;
        let mut pixels = image::RgbImage::new(width as u32, height as u32);
        for y in 0..height {
            for x in 0..width {
                let value = ((x * 7 + y * 13) % 256) as u8;
                pixels.put_pixel(
                    x as u32,
                    y as u32,
                    image::Rgb([value, value / 2, 255 - value]),
                );
            }
        }
        let dynamic = image::DynamicImage::ImageRgb8(pixels);
        let grid = qwen_smart_resize(width, height, &encoder.config).unwrap();
        let normalized = crate::app::media::normalize_resized_image(
            &dynamic,
            grid.image_width(),
            grid.image_height(),
            &encoder.config.image_mean,
            &encoder.config.image_std,
        )
        .unwrap();

        let encode = |mode: &str| -> Vec<f32> {
            let device = mode != "cpu";
            let scope = if device {
                ComputePolicy::Vulkan.enter_legacy_scope()
            } else {
                ComputePolicy::Cpu.enter_legacy_scope()
            };
            let _scope = scope;
            for flag in ["RMI_VISION_DEVICE_MATMUL", "RMI_VISION_DEVICE_ATTENTION"] {
                match mode {
                    "device" => std::env::set_var(flag, "1"),
                    "attention" if flag.ends_with("ATTENTION") => std::env::set_var(flag, "1"),
                    "matmul" if flag.ends_with("MATMUL") => std::env::set_var(flag, "1"),
                    _ => std::env::remove_var(flag),
                }
            }
            let mut scratch = VisionScratchpad::new(&encoder.config);
            encoder
                .encode_image(
                    &normalized,
                    grid.image_width(),
                    grid.image_height(),
                    &mut scratch,
                    &pool,
                )
                .unwrap();
            scratch.projected.clone()
        };

        let mode = std::env::var("RMI_QWEN35_MODE").unwrap_or_default();
        let host_embeddings = encode("cpu");
        let device_embeddings = encode(&mode);
        let n_vis_tokens = grid.token_count();

        // The prompt: the image placeholder run plus a question.
        let tokenizer = BPETokenizer::from_gguf_metadata(|key| llm_source.metadata(key).cloned())
            .expect("the tokenizer");
        let (start_name, pad_name, end_name) = MediaKind::Image.placeholder_tokens();
        let image_token_id = tokenizer.special_token_id(pad_name).expect("the pad token");
        let vision_start = tokenizer
            .special_token_id(start_name)
            .expect("the start token");
        let vision_end = tokenizer.special_token_id(end_name).expect("the end token");
        let mut content = vec![vision_start];
        content.extend(std::iter::repeat(image_token_id).take(n_vis_tokens));
        content.push(vision_end);
        content.extend(tokenizer.encode(
            "Describe this picture in one sentence.",
            EncodeOptions {
                add_special: false,
                parse_special: false,
            },
        ));
        let mut prompt_ids = Vec::new();
        append_qwen_message_tokens(&mut prompt_ids, &tokenizer, "user", &content).unwrap();
        append_qwen_assistant_prefix(&mut prompt_ids, &tokenizer, false).unwrap();
        let prompt_tokens: Vec<i32> = prompt_ids
            .iter()
            .map(|id| i32::try_from(*id).unwrap())
            .collect();
        let (positions, _) =
            build_qwen35_positions(&prompt_ids, Some(image_token_id), &[grid]).unwrap();

        let answer = |embeddings: &[f32]| -> Vec<f32> {
            // The text tower stays on the host in both runs.
            let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
            let mut llm = HybridTextModel::from_source(llm_source.as_ref()).unwrap();
            let max_seq = (prompt_tokens.len() + 1).min(llm.trunk().config.context_limit());
            let prompt_embd = inject_vision_embeddings(
                llm.trunk(),
                &prompt_tokens,
                Some(image_token_id as i32),
                embeddings,
                n_vis_tokens,
                llm.trunk().config.n_embd,
            )
            .unwrap();
            let mut session = HybridSession::new_with_prefill_batch_size(
                &mut llm,
                max_seq,
                crate::core::prefill::DEFAULT_PREFILL_BATCH_SIZE,
                Arc::clone(&pool),
            )
            .unwrap();
            session
                .step(&prompt_embd, prompt_tokens.len(), &positions)
                .unwrap()
        };

        let host_logits = answer(&host_embeddings);
        let device_logits = answer(&device_embeddings);
        assert_eq!(host_logits.len(), device_logits.len());

        let best = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        // The margin says how close the decision was to flipping: a small
        // margin would make the agreement a coincidence rather than a
        // property of the two paths.
        let margin = |values: &[f32]| {
            let mut sorted: Vec<f32> = values.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            sorted[0] - sorted[1]
        };
        let difference: f64 = host_logits
            .iter()
            .zip(&device_logits)
            .map(|(a, b)| f64::from(*a - *b) * f64::from(*a - *b))
            .sum();
        let norm: f64 = host_logits
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum();
        let relative_l2 = (difference / norm.max(f64::MIN_POSITIVE)).sqrt();
        eprintln!(
            "text logits: relative_l2={relative_l2:.6e} host_top1={} device_top1={} \
             host_margin={:.6e} device_margin={:.6e}",
            best(&host_logits),
            best(&device_logits),
            margin(&host_logits),
            margin(&device_logits),
        );
        assert_eq!(
            best(&host_logits),
            best(&device_logits),
            "the device tower changed the text tower's answer"
        );
    }
}
