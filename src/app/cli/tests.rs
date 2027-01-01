use super::*;
use crate::core::tensor::{GGMLType, MetaValue, MetaValueType, TensorInfo, TensorSource};
use crate::core::tokenizer::BPETokenizer;
use crate::models::qwen3::asr::model::{normalize_language, TranscriptionOptions};
use std::collections::HashMap;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

#[test]
fn speech_postprocessor_requires_a_component_pair_and_rejects_scoring() {
    for flags in [
        vec!["rmi", "--model", "x.gguf", "--tts-model", "talker.gguf"],
        vec!["rmi", "--model", "x.gguf", "--tts-mmproj", "codec.gguf"],
        vec![
            "rmi",
            "--model",
            "x.gguf",
            "--tts-model",
            "talker.gguf",
            "--tts-mmproj",
            "codec.gguf",
            "--jev",
        ],
    ] {
        assert!(validate_cli_options(&parse_cli_options(&args(&flags)).unwrap()).is_err());
    }
}

#[test]
fn speech_postprocessor_accepts_an_explicit_voice() {
    for mode in [
        ["--audio", "input.wav", "--out", "answer.wav"].as_slice(),
        ["--serve"].as_slice(),
    ] {
        let mut flags = vec![
            "rmi",
            "--model",
            "thinker.gguf",
            "--mmproj",
            "audio.gguf",
            "--tts-model",
            "talker.gguf",
            "--tts-mmproj",
            "code2wav.gguf",
            "--voice",
            "brand_zh",
        ];
        flags.extend_from_slice(mode);
        let options = parse_cli_options(&args(&flags)).unwrap();
        validate_cli_options(&options).unwrap();
    }
}

#[test]
fn compute_policy_options_are_shared_and_unambiguous() {
    use crate::compute::ComputePolicy::{Auto, Cpu, Vulkan};
    for (flags, expected) in [
        (vec!["rmi"], Cpu),
        (vec!["rmi", "--gpu"], Auto),
        (vec!["rmi", "--compute", "cpu"], Cpu),
        (vec!["rmi", "--compute", "auto"], Auto),
        (vec!["rmi", "--compute", "vulkan"], Vulkan),
    ] {
        assert_eq!(
            parse_cli_options(&args(&flags)).unwrap().compute_policy(),
            expected
        );
    }
    for flags in [
        vec!["rmi", "--compute"],
        vec!["rmi", "--compute", "bogus"],
        vec!["rmi", "--compute", "--gpu"],
        vec!["rmi", "--gpu", "--compute", "cpu"],
        vec!["rmi", "--compute", "auto", "--gpu"],
        vec!["rmi", "--compute", "cpu", "--compute", "vulkan"],
    ] {
        assert!(parse_cli_options(&args(&flags)).is_err(), "{flags:?}");
    }
}

#[test]
fn compute_vulkan_reports_modes_without_a_complete_device_path() {
    for mode in ["--embedding", "--tts", "--yue2", "--dreamx"] {
        let options = parse_cli_options(&args(&["rmi", "--compute", "vulkan", mode])).unwrap();
        // The mode no longer blocks the request: `--compute vulkan` asks
        // for a device, and the mode is reported instead.
        assert!(options.validate_compute_mode().is_ok(), "{mode}");
        assert!(options.vulkan_partial_mode().is_some(), "{mode}");
    }
    // `--bench`, `--profile` and `--dump-logits` decorate the text path
    // instead of picking a forward path of their own.
    for mode in ["--bench", "--profile", "--dump-logits"] {
        let options = parse_cli_options(&args(&["rmi", "--compute", "vulkan", mode])).unwrap();
        assert!(options.validate_compute_mode().is_ok(), "{mode}");
        assert!(options.vulkan_partial_mode().is_none(), "{mode}");
    }
    let options = parse_cli_options(&args(&["rmi", "--compute", "vulkan"])).unwrap();
    assert!(options.validate_compute_mode().is_ok());
    assert!(options.vulkan_partial_mode().is_none());
    assert!(options.validate_compute_model("gemma4").is_ok());
    assert!(options.validate_compute_model("qwen3").is_ok());
}

#[test]
fn jev_waits_for_the_scorer_before_reporting_a_partial_device_path() {
    for compute in ["cpu", "auto", "vulkan"] {
        // Server startup has no --jev flag but offers the same scorer.
        for mode in ["--jev", "--serve"] {
            let options = parse_cli_options(&args(&["rmi", "--compute", compute, mode])).unwrap();
            assert_eq!(options.vulkan_partial_mode(), None);
            for arch in ["dory", "qwen3"] {
                assert!(!options.jev_device_path_is_partial(Some(arch)));
            }
            for arch in [Some("qwen2"), None] {
                assert_eq!(
                    options.jev_device_path_is_partial(arch),
                    compute == "vulkan"
                );
            }
        }
    }
}

#[test]
fn tts_device_path_is_reported_per_architecture() {
    let tts = |flags: &[&str]| parse_cli_options(&args(flags)).unwrap();

    // Audio8 TTS puts its whole graph on the device, so `--tts` is not a
    // partial mode for it; the frontend decides once it has the arch.
    let arktts = tts(&["rmi", "--compute", "vulkan", "--tts"]);
    assert!(!arktts.tts_device_path_is_partial("arktts"));
    // Other TTS frontends have no complete device path and still report it.
    assert!(arktts.tts_device_path_is_partial("breeze"));
    assert!(arktts.tts_device_path_is_partial("pivo"));

    let cpu = tts(&["rmi", "--compute", "cpu", "--tts"]);
    assert!(!cpu.tts_device_path_is_partial("breeze"));
    let text = tts(&["rmi", "--compute", "vulkan"]);
    assert!(!text.tts_device_path_is_partial("breeze"));
}

struct TestTensorSource {
    info: TensorInfo,
    bytes: Vec<u8>,
}

impl TensorSource for TestTensorSource {
    fn metadata(&self, _key: &str) -> Option<&MetaValue> {
        None
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        (name == self.info.name).then_some(&self.info)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        (name == self.info.name).then_some(&self.bytes)
    }
}

#[test]
fn embedding_output_accepts_only_summary_or_raw() {
    assert_eq!(
        parse_embedding_output(Some("summary")).unwrap(),
        EmbeddingOutput::Summary,
    );
    assert_eq!(
        parse_embedding_output(Some("raw")).unwrap(),
        EmbeddingOutput::Raw,
    );
    assert!(parse_embedding_output(Some("json")).is_err());
    assert!(parse_embedding_output(None).is_err());
}

#[test]
fn default_threads_are_capped_but_explicit_value_wins() {
    assert_eq!(resolve_thread_count(0, 16), 8);
    assert_eq!(resolve_thread_count(0, 4), 4);
    assert_eq!(resolve_thread_count(0, 0), 1);
    assert_eq!(resolve_thread_count(12, 16), 12);
}

#[test]
fn mage_arguments_preserve_reference_order_and_require_values() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--width",
        "16",
        "--height",
        "32",
        "--cfg",
        "5",
        "--noise",
        "noise.f32",
        "--image",
        "first.png",
        "--reference",
        "second.png",
        "--reference",
        "third.png",
    ]))
    .unwrap();
    assert_eq!(
        (options.width, options.height, options.cfg),
        (Some(16), Some(32), Some(5.0))
    );
    assert_eq!(options.noise, Some("noise.f32".into()));
    assert_eq!(options.image, Some("first.png".into()));
    assert_eq!(
        options.references,
        vec![PathBuf::from("second.png"), PathBuf::from("third.png")]
    );
    assert!(validate_cli_options(&options)
        .unwrap_err()
        .contains("Mage-Flow"));
    for flag in ["--width", "--height", "--cfg", "--noise", "--reference"] {
        assert!(parse_cli_options(&args(&["rmi", flag])).is_err());
        assert!(parse_cli_options(&args(&["rmi", flag, "--prompt"])).is_err());
    }
}

#[test]
fn qwen_image_turbo_flag_is_accepted() {
    assert!(
        parse_cli_options(&args(&["rmi", "--qwen-image-turbo"]))
            .unwrap()
            .qwen_image_turbo
    );
    assert!(!CliOptions::default().qwen_image_turbo);
}

#[test]
fn qwen_image_cli_parses_latent_shape_and_rejects_nonfinite_timestep() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--qwen-latent-width",
        "24",
        "--qwen-latent-height",
        "32",
        "--qwen-timestep",
        "250.5",
    ]))
    .unwrap();
    assert_eq!(options.qwen_latent_width, Some(24));
    assert_eq!(options.qwen_latent_height, Some(32));
    assert_eq!(options.qwen_timestep, Some(250.5));
    assert!(parse_cli_options(&args(&["rmi", "--qwen-timestep", "NaN"])).is_err());
}

#[test]
fn normal_generation_does_not_run_the_final_unused_forward() {
    assert_eq!(inference_step_budget(5, 32, false), 36);
    assert_eq!(inference_step_budget(5, 0, false), 5);
}

#[test]
fn bench_budget_has_exact_decode_eval_count() {
    assert_eq!(inference_step_budget(5, 32, true), 37);
    assert_eq!(per_second(32, Duration::from_millis(250)), 128.0);
}

#[test]
fn qwen3vl_rejects_legacy_decoder_modes() {
    for (result, expected_mode) in [
        (
            validate_qwen3vl_decoder_mode("qwen3vl", true, false, false, KvFormat::F16, false),
            "--dump-logits",
        ),
        (
            validate_qwen3vl_decoder_mode("qwen3vl", false, true, false, KvFormat::F16, false),
            "--bench",
        ),
        (
            validate_qwen3vl_decoder_mode("qwen3vl", false, false, true, KvFormat::F16, false),
            "--profile",
        ),
        (
            validate_qwen3vl_decoder_mode("qwen3vl", false, false, false, KvFormat::F32, false),
            "--kv-cache f32",
        ),
        (
            validate_qwen3vl_decoder_mode("qwen3vl", false, false, false, KvFormat::F16, true),
            "interactive mode",
        ),
    ] {
        assert!(result.unwrap_err().contains(expected_mode));
    }

    assert!(
        validate_qwen3vl_decoder_mode("qwen3vl", false, false, false, KvFormat::F16, false).is_ok()
    );
    assert!(validate_qwen3vl_decoder_mode("qwen3", true, true, true, KvFormat::F32, true).is_ok());
}

fn asr_cli_options() -> CliOptions {
    CliOptions {
        model: "missing.gguf".into(),
        mmproj: Some("missing-mmproj.gguf".into()),
        audio: Some("missing.wav".into()),
        ..CliOptions::default()
    }
}

fn args(values: &[&str]) -> Vec<String> {
    values.iter().map(ToString::to_string).collect()
}

#[test]
fn yue2_cli_resolves_complete_create_request() {
    let parsed = parse_cli_options(&args(&[
        "rmi",
        "--yue2",
        "--model",
        "main.gguf",
        "--vae",
        "vae.gguf",
        "--prompt",
        "jazz",
        "--lyrics",
        "hello",
        "--out",
        "song.wav",
        "--seed",
        "831001",
        "--max-tokens",
        "400",
        "--steps",
        "32",
    ]))
    .unwrap();
    let resolved = yue2_cli_options(&parsed).unwrap().unwrap();
    assert_eq!(resolved.seed, 831001);
    assert_eq!(resolved.semantic.max_tokens, 400);
    assert_eq!(resolved.steps, 32);
}

#[test]
fn yue2_cli_rejects_incomplete_conflicting_or_invalid_requests_before_load() {
    for argv in [
        vec!["rmi", "--yue2", "--model", "missing.gguf"],
        vec![
            "rmi", "--yue2", "--model", "m", "--vae", "v", "--prompt", " ", "--lyrics", "x",
            "--out", "x.wav",
        ],
        vec![
            "rmi", "--yue2", "--model", "m", "--vae", "v", "--prompt", "x", "--lyrics", " ",
            "--out", "x.wav",
        ],
        vec![
            "rmi", "--yue2", "--model", "m", "--vae", "v", "--prompt", "x", "--lyrics", "y",
            "--out", "x.flac",
        ],
        vec![
            "rmi", "--yue2", "--model", "m", "--vae", "v", "--prompt", "x", "--lyrics", "y",
            "--out", "x.wav", "--tts",
        ],
        vec![
            "rmi", "--yue2", "--model", "m", "--vae", "v", "--prompt", "x", "--lyrics", "y",
            "--out", "x.wav", "--steps", "0",
        ],
    ] {
        let options = parse_cli_options(&args(&argv)).unwrap();
        assert!(validate_cli_options(&options).is_err(), "{argv:?}");
    }
}

#[test]
fn planner_cli_requires_complete_component_set() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "vlm.gguf",
        "--mmproj",
        "mmproj.gguf",
        "--planner",
        "planner.gguf",
        "--scenes",
        "scenes.jsonl",
        "--image-root",
        "frames",
        "--mode",
        "direct_planning",
        "--num-samples",
        "1",
        "--num-steps",
        "10",
        "--seed",
        "42",
        "--output",
        "predictions.jsonl",
    ]))
    .unwrap();
    let planner = qwen_drive_cli_options(&options).unwrap().unwrap();
    assert_eq!(planner.model, PathBuf::from("vlm.gguf"));
    assert_eq!(planner.mmproj, PathBuf::from("mmproj.gguf"));
    assert_eq!(planner.output, PathBuf::from("predictions.jsonl"));
    assert_eq!(planner.samples, 1);
    assert_eq!(planner.steps, 10);
    assert_eq!(planner.seed, 42);
    assert!(z_image_cli_options(&options).unwrap().is_none());

    let incomplete = parse_cli_options(&args(&["rmi", "--planner", "p.gguf"])).unwrap();
    assert!(qwen_drive_cli_options(&incomplete).is_err());
}

#[test]
fn cli_parses_mtp_draft_strictly() {
    let parsed = parse_cli_options(&args(&["rmi", "--mtp-draft", "4"])).unwrap();
    assert_eq!(parsed.effective_mtp_draft(), 4);
    assert!(parse_cli_options(&args(&["rmi", "--mtp-draft", "x"])).is_err());
    assert!(parse_cli_options(&args(&["rmi", "--mtp-draft"])).is_err());
    // The default is no speculative decoding at all.
    let plain = parse_cli_options(&args(&["rmi"])).unwrap();
    assert_eq!(plain.effective_mtp_draft(), 0);
}

#[test]
fn cli_parses_prefill_batch_size_strictly() {
    assert_eq!(
        CliOptions::default()
            .effective_prefill_batch_size()
            .unwrap(),
        crate::core::prefill::DEFAULT_PREFILL_BATCH_SIZE
    );
    let parsed = parse_cli_options(&args(&["rmi", "--prefill-batch-size", "32"])).unwrap();
    assert_eq!(parsed.effective_prefill_batch_size().unwrap(), 32);
    assert!(parse_cli_options(&args(&["rmi", "--prefill-batch-size", "x"])).is_err());
    let zero = parse_cli_options(&args(&["rmi", "--prefill-batch-size", "0"])).unwrap();
    assert!(zero.effective_prefill_batch_size().is_err());
}

#[test]
fn video_input_is_parsed_and_media_inputs_are_exclusive() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "model.gguf",
        "--video",
        "clip.mp4",
    ]))
    .unwrap();
    assert_eq!(options.video.as_deref(), Some(Path::new("clip.mp4")));
    assert!(options.audio.is_none());

    let mixed = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "model.gguf",
        "--embedding",
        "--image",
        "still.png",
        "--video",
        "clip.mp4",
    ]))
    .unwrap();
    assert!(validate_cli_options(&mixed)
        .unwrap_err()
        .contains("only one of --image, --video, or --audio"));
}

#[test]
fn z_image_cli_requires_all_components_prompt_and_out() {
    let complete = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "dit.gguf",
        "--text-encoder",
        "text.gguf",
        "--vae",
        "vae.gguf",
        "--prompt",
        "fox",
        "--out",
        "fox.png",
        "--seed",
        "42",
    ]))
    .unwrap();
    assert_eq!(z_image_cli_options(&complete).unwrap().unwrap().seed, 42);
    for argv in [
        ["rmi", "--model", "dit.gguf", "--text-encoder", "text.gguf"].as_slice(),
        [
            "rmi", "--model", "dit.gguf", "--vae", "vae.gguf", "--prompt", "fox",
        ]
        .as_slice(),
    ] {
        assert!(
            z_image_cli_options(&parse_cli_options(&args(argv)).unwrap()).is_err(),
            "{argv:?}"
        );
    }
}

#[test]
fn dreamx_cli_requires_model_mmproj_image_prompt_and_out() {
    let complete = parse_cli_options(&args(&[
        "rmi",
        "--dreamx",
        "--model",
        "dreamx.gguf",
        "--mmproj",
        "mmproj.gguf",
        "--image",
        "first.png",
        "--prompt",
        "scene",
        "--out",
        "scene.mp4",
    ]))
    .unwrap();
    let dreamx = dreamx_cli_options(&complete).unwrap().unwrap();
    assert_eq!(dreamx.model, PathBuf::from("dreamx.gguf"));
    assert_eq!(dreamx.mmproj, PathBuf::from("mmproj.gguf"));
    assert_eq!(dreamx.image, PathBuf::from("first.png"));
    assert_eq!(dreamx.prompt, "scene");
    assert_eq!(dreamx.out, PathBuf::from("scene.mp4"));
    assert_eq!(dreamx.options, DreamXOptions::default());

    for argv in [
        vec![
            "rmi",
            "--dreamx",
            "--mmproj",
            "mmproj.gguf",
            "--image",
            "first.png",
            "--prompt",
            "scene",
            "--out",
            "scene.mp4",
        ],
        vec![
            "rmi",
            "--dreamx",
            "--model",
            "dreamx.gguf",
            "--image",
            "first.png",
            "--prompt",
            "scene",
            "--out",
            "scene.mp4",
        ],
        vec![
            "rmi",
            "--dreamx",
            "--model",
            "dreamx.gguf",
            "--mmproj",
            "mmproj.gguf",
            "--prompt",
            "scene",
            "--out",
            "scene.mp4",
        ],
        vec![
            "rmi",
            "--dreamx",
            "--model",
            "dreamx.gguf",
            "--mmproj",
            "mmproj.gguf",
            "--image",
            "first.png",
            "--out",
            "scene.mp4",
        ],
        vec![
            "rmi",
            "--dreamx",
            "--model",
            "dreamx.gguf",
            "--mmproj",
            "mmproj.gguf",
            "--image",
            "first.png",
            "--prompt",
            "scene",
        ],
    ] {
        let options = parse_cli_options(&args(&argv)).unwrap();
        assert!(dreamx_cli_options(&options).is_err(), "{argv:?}");
    }
}

#[test]
fn dreamx_cli_parses_pipeline_controls() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--dreamx",
        "--model",
        "dreamx.gguf",
        "--mmproj",
        "mmproj.gguf",
        "--image",
        "first.png",
        "--prompt",
        "scene",
        "--negative-prompt",
        "blur",
        "--out",
        "scene.mp4",
        "--duration",
        "0.2",
        "--fps",
        "5",
        "--steps",
        "1",
        "--seed",
        "-7",
        "--target-spatial-tokens",
        "4",
        "--no-refine",
        "--refine",
        "--refiner-kv-len",
        "3",
        "--latent-upsample",
        "causal2d",
        "--refiner-decoder",
        "lightvae",
        "--dry-run",
        "--overwrite",
        "--allow-memory-overcommit",
    ]))
    .unwrap();
    let dreamx = dreamx_cli_options(&options).unwrap().unwrap();
    assert_eq!(dreamx.negative_prompt.as_deref(), Some("blur"));
    assert_eq!(dreamx.options.duration_seconds, 0.2);
    assert_eq!(dreamx.options.fps, 5);
    assert_eq!(dreamx.options.steps, 1);
    assert_eq!(dreamx.options.seed, -7);
    assert_eq!(dreamx.options.target_spatial_tokens, 4);
    assert!(dreamx.options.refine);
    assert_eq!(dreamx.options.refiner.kv_len, 3);
    assert_eq!(
        dreamx.options.refiner.latent_upsample,
        LatentUpsampleKind::Causal2d
    );
    assert_eq!(dreamx.options.refiner.decoder, RefinerDecoderKind::LightVae);
    assert!(dreamx.dry_run);
    assert!(dreamx.overwrite);
    assert!(dreamx.allow_memory_overcommit);
}

#[test]
fn dreamx_seed_is_not_claimed_by_z_image() {
    let options = parse_cli_options(&args(&["rmi", "--dreamx", "--seed", "-7"])).unwrap();
    assert!(z_image_cli_options(&options).unwrap().is_none());
}

#[test]
fn dreamx_cli_rejects_malformed_controls() {
    for argv in [
        vec!["rmi", "--dreamx", "--duration", "nan"],
        vec!["rmi", "--dreamx", "--fps", "0"],
        vec!["rmi", "--dreamx", "--target-spatial-tokens", "0"],
        vec!["rmi", "--dreamx", "--refiner-kv-len", "0"],
        vec!["rmi", "--dreamx", "--latent-upsample", "nearest"],
        vec!["rmi", "--dreamx", "--refiner-decoder", "fast"],
        vec!["rmi", "--dreamx", "--negative-prompt"],
    ] {
        assert!(
            parse_cli_options(&args(&argv))
                .and_then(|options| dreamx_cli_options(&options).map(|_| options))
                .is_err(),
            "{argv:?}"
        );
    }
}

#[test]
fn dreamx_cli_rejects_edit_only_options() {
    let base = [
        "rmi",
        "--dreamx",
        "--model",
        "dreamx.gguf",
        "--mmproj",
        "mmproj.gguf",
        "--image",
        "first.png",
        "--prompt",
        "scene",
        "--out",
        "scene.mp4",
    ];
    for (extra, expected) in [
        (vec!["--source-audio", "source.wav"], "--source-audio"),
        (vec!["--source-text", "source"], "--source-text"),
        (vec!["--target-text", "target"], "--target-text"),
        (vec!["--instruction", "replace"], "--instruction"),
        (vec!["--use-xvector", "auto"], "--use-xvector"),
    ] {
        let mut argv = base.to_vec();
        argv.extend(extra);
        let error = validate_cli_options(&parse_cli_options(&args(&argv)).unwrap()).unwrap_err();
        assert!(error.contains(expected), "{argv:?}: {error}");
    }
}

#[test]
fn astronex_cli_requires_explicit_pair_prompt_and_mp4() {
    let complete = parse_cli_options(&args(&[
        "rmi",
        "--astronex",
        "--model",
        "astronex.gguf",
        "--mmproj",
        "components.gguf",
        "--prompt",
        "a red kite",
        "--out",
        "kite.mp4",
        "--cfg-scale",
        "4.5",
    ]))
    .unwrap();
    let resolved = astronex_cli_options(&complete).unwrap().unwrap();
    assert_eq!(resolved.model, PathBuf::from("astronex.gguf"));
    assert_eq!(resolved.mmproj, PathBuf::from("components.gguf"));
    assert_eq!(resolved.prompt, "a red kite");
    assert_eq!(resolved.out, PathBuf::from("kite.mp4"));
    assert_eq!(resolved.options.frames, 9);
    assert_eq!(resolved.options.steps, 8);
    assert_eq!(resolved.options.guidance_scale, 4.5);

    for argv in [
        vec![
            "rmi",
            "--astronex",
            "--mmproj",
            "components.gguf",
            "--prompt",
            "x",
            "--out",
            "x.mp4",
        ],
        vec![
            "rmi",
            "--astronex",
            "--model",
            "m.gguf",
            "--prompt",
            "x",
            "--out",
            "x.mp4",
        ],
        vec![
            "rmi",
            "--astronex",
            "--model",
            "m.gguf",
            "--mmproj",
            "c.gguf",
            "--out",
            "x.mp4",
        ],
        vec![
            "rmi",
            "--astronex",
            "--model",
            "m.gguf",
            "--mmproj",
            "c.gguf",
            "--prompt",
            "x",
            "--out",
            "x.png",
        ],
    ] {
        let options = parse_cli_options(&args(&argv)).unwrap();
        assert!(validate_cli_options(&options).is_err(), "{argv:?}");
    }
}

#[test]
fn astronex_cli_rejects_non_contract_frames_steps_and_routes() {
    for (extra, expected) in [
        (vec!["--width", "15"], "multiples of 16"),
        (vec!["--video-frames", "0"], "frame count"),
        (vec!["--steps", "4"], "8-step"),
        (
            vec!["--video-frames", "9", "--steps", "8", "--dreamx"],
            "--dreamx",
        ),
        (
            vec!["--video-frames", "9", "--steps", "8", "--frames", "8"],
            "--frames",
        ),
    ] {
        let mut argv = vec![
            "rmi",
            "--astronex",
            "--model",
            "m.gguf",
            "--mmproj",
            "c.gguf",
            "--prompt",
            "x",
            "--out",
            "x.mp4",
        ];
        argv.extend(extra);
        let error = validate_cli_options(&parse_cli_options(&args(&argv)).unwrap()).unwrap_err();
        assert!(error.contains(expected), "{argv:?}: {error}");
    }
}

#[test]
fn perception_cli_requires_frame_manifest_and_perception_head() {
    let argv = args(&[
        "rmi",
        "--model",
        "vlm.gguf",
        "--mmproj",
        "mmproj.gguf",
        "--perception",
        "perception.gguf",
        "--frames",
        "frame-dir",
        "--output",
        "result.json",
    ]);
    let options = parse_cli_options(&argv).unwrap();
    let drive = qwen_drive_cli_options(&options).unwrap().unwrap();
    assert!(matches!(drive.head, QwenDriveHead::Perception(_)));
    assert_eq!(drive.frames.as_deref(), Some(Path::new("frame-dir")));

    let missing = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "vlm.gguf",
        "--mmproj",
        "mmproj.gguf",
        "--perception",
        "perception.gguf",
        "--output",
        "result.json",
    ]))
    .unwrap();
    assert!(qwen_drive_cli_options(&missing)
        .unwrap_err()
        .contains("--frames"));
}

#[test]
fn seed_requires_a_signed_i64_value() {
    assert!(parse_cli_options(&args(&["rmi", "--seed"])).is_err());
    assert!(parse_cli_options(&args(&["rmi", "--seed", "nan"])).is_err());
}

#[test]
fn dots_edit_cli_parses_and_validates_before_model_loading() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--tts",
        "--edit",
        "--model",
        "edit.gguf",
        "--mmproj",
        "edit-mmproj.gguf",
        "--source-audio",
        "source.wav",
        "--instruction",
        "<del>旧</del><ins>新</ins>",
        "--use-xvector",
        "auto",
        "--max-tokens",
        "8",
        "--steps",
        "2",
        "--seed",
        "42",
        "--out",
        "edited.wav",
    ]))
    .unwrap();
    assert!(options.edit);
    assert_eq!(
        options.source_audio.as_deref(),
        Some(Path::new("source.wav"))
    );
    assert_eq!(options.use_xvector, XVectorMode::Auto);
    assert!(validate_cli_options(&options).is_ok());
}

#[test]
fn dots_edit_cli_rejects_incomplete_or_cross_mode_inputs() {
    let parse = |values: &[&str]| parse_cli_options(&args(values)).unwrap();
    for invalid in [
        vec!["rmi", "--source-audio", "source.wav"],
        vec!["rmi", "--use-xvector", "auto"],
        vec![
            "rmi",
            "--tts",
            "--edit",
            "--mmproj",
            "m",
            "--out",
            "o",
            "--instruction",
            "x",
        ],
        vec![
            "rmi",
            "--tts",
            "--edit",
            "--mmproj",
            "m",
            "--out",
            "o",
            "--source-audio",
            "s.wav",
        ],
        vec![
            "rmi",
            "--tts",
            "--edit",
            "--mmproj",
            "m",
            "--out",
            "o",
            "--source-audio",
            "s.wav",
            "--instruction",
            "x",
            "--ref-audio",
            "r.wav",
        ],
    ] {
        assert!(
            validate_cli_options(&parse(&invalid)).is_err(),
            "{invalid:?}"
        );
    }
    assert!(parse_cli_options(&args(&["rmi", "--use-xvector", "maybe"])).is_err());
}

#[test]
fn seed_is_valid_for_tts_but_still_rejected_for_unscoped_model_mode() {
    let tts = parse_cli_options(&args(&[
        "rmi", "--tts", "--model", "m", "--mmproj", "p", "--prompt", "hello", "--seed", "7",
        "--out", "o.wav",
    ]))
    .unwrap();
    assert!(validate_cli_options(&tts).is_ok());
    for serve in [false, true] {
        let mut args = args(&[
            "rmi",
            "--model",
            "thinker.gguf",
            "--mmproj",
            "audio.gguf",
            "--tts-model",
            "talker.gguf",
            "--tts-mmproj",
            "codec.gguf",
            "--prompt",
            "hello",
            "--seed",
            "7",
            "--out",
            "o.wav",
        ]);
        if serve {
            args.push("--serve".into());
        }
        let composed = parse_cli_options(&args).unwrap();
        assert!(validate_cli_options(&composed).is_ok());
    }
    let plain = parse_cli_options(&args(&["rmi", "--seed", "7"])).unwrap();
    assert!(validate_cli_options(&plain)
        .unwrap_err()
        .contains("Z-Image"));
}

#[test]
fn validate_cli_options_enforces_z_image_contract() {
    let parse = |values: &[&str]| parse_cli_options(&args(values)).unwrap();
    assert!(validate_cli_options(&parse(&["rmi", "--seed", "42"])).is_err());
    assert!(validate_cli_options(&parse(&["rmi", "--text-encoder", "text.gguf",])).is_err());
    assert!(validate_cli_options(&parse(&[
        "rmi",
        "--text-encoder",
        "text.gguf",
        "--vae",
        "vae.gguf",
        "--prompt",
        "fox",
        "--out",
        "fox.png",
    ]))
    .is_err());
    assert!(validate_cli_options(&parse(&[
        "rmi",
        "--model",
        "dit.gguf",
        "--text-encoder",
        "text.gguf",
        "--vae",
        "vae.gguf",
        "--prompt",
        "fox",
        "--out",
        "fox.png",
    ]))
    .is_ok());
}

#[test]
fn identified_ranked_text_runtime_owns_its_sampling_flags() {
    let mut options = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "model.gguf",
        "--prompt",
        "hello",
        "--top-k",
        "7",
        "--top-p",
        "0.8",
        "--seed",
        "42",
    ]))
    .unwrap();
    let capability = crate::models::edgeinstant::RANKED_SAMPLING;
    assert!(validate_cli_options(&options).is_err());
    validate_cli_options_with_sampling(&options, capability).unwrap();
    assert!(z_image_cli_options_with_sampling(&options, capability)
        .unwrap()
        .is_none());
    options.video_solver = Some("unipc".into());
    assert!(validate_cli_options_with_sampling(&options, capability)
        .unwrap_err()
        .contains("require a supported text-to-video model"));
    options.video_solver = None;
    options.video_shift = Some(3.0);
    assert!(validate_cli_options_with_sampling(&options, capability)
        .unwrap_err()
        .contains("require a supported text-to-video model"));
}

#[test]
fn z_image_rejects_other_modes_before_model_loading() {
    let base = [
        "rmi",
        "--model",
        "dit.gguf",
        "--text-encoder",
        "text.gguf",
        "--vae",
        "vae.gguf",
        "--prompt",
        "fox",
        "--out",
        "fox.png",
    ];
    for (extra, expected) in [
        (vec!["--tts"], "--tts"),
        (vec!["--audio", "speech.wav"], "--audio"),
        (vec!["--ref-audio", "voice.wav"], "--ref-audio"),
        (vec!["--image", "input.png"], "--image"),
        (vec!["--mmproj", "mmproj.gguf"], "--mmproj"),
        (vec!["--embedding"], "--embedding"),
        (vec!["--dump-logits"], "--dump-logits"),
        (vec!["--bench"], "--bench"),
        (vec!["--profile"], "--profile"),
        (vec!["--thinking"], "--thinking"),
        (vec!["--language", "en"], "--language"),
        (vec!["--transcript-mode", "clean"], "--transcript-mode"),
        (vec!["--max-tokens", "1"], "--max-tokens"),
        (vec!["--temp", "0"], "--temp"),
        (vec!["--embedding-output", "raw"], "--embedding-output"),
    ] {
        let mut argv = base.to_vec();
        argv.extend(extra);
        let error = validate_cli_options(&parse_cli_options(&args(&argv)).unwrap()).unwrap_err();
        assert!(error.contains(expected), "{argv:?}: {error}");
    }
    let mut argv = base.to_vec();
    argv.push("--gpu");
    validate_cli_options(&parse_cli_options(&args(&argv)).unwrap()).unwrap();
}

#[test]
fn z_image_cli_rejects_malformed_steps_and_resolution() {
    for flag in ["--steps", "--resolution"] {
        assert!(
            parse_cli_options(&args(&[
                "rmi",
                "--text-encoder",
                "text.gguf",
                "--vae",
                "vae.gguf",
                "--prompt",
                "fox",
                "--out",
                "fox.png",
                flag,
                "nope",
            ]))
            .is_err(),
            "{flag}"
        );
        assert!(parse_cli_options(&args(&["rmi", flag])).is_err(), "{flag}");
    }
}

#[test]
fn z_image_component_flags_require_values() {
    for flag in ["--text-encoder", "--vae"] {
        assert!(parse_cli_options(&args(&["rmi", flag])).is_err(), "{flag}");
        assert!(
            parse_cli_options(&args(&["rmi", flag, ""])).is_err(),
            "{flag}"
        );
    }
}

#[test]
fn tts_cli_requires_complete_waveform_inputs_before_model_load() {
    let parse = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(ToString::to_string).collect();
        parse_cli_options(&args).unwrap()
    };

    let valid = parse(&[
        "rmi",
        "--tts",
        "--model",
        "missing.gguf",
        "--mmproj",
        "missing-mmproj.gguf",
        "--prompt",
        "hello",
        "--language",
        "cn",
        "--ref-audio",
        "speaker.wav",
        "--out",
        "output.wav",
    ]);
    assert_eq!(valid.ref_audio.as_deref(), Some(Path::new("speaker.wav")));
    assert!(validate_cli_options(&valid).is_ok());

    for args in [
        vec!["rmi", "--ref-audio", "speaker.wav"],
        vec!["rmi", "--tts", "--prompt", "hello", "--out", "output.wav"],
        vec!["rmi", "--tts", "--prompt", "hello", "--mmproj", "mm.gguf"],
        vec![
            "rmi", "--tts", "--prompt", "", "--mmproj", "mm.gguf", "--out", "o.wav",
        ],
    ] {
        let options = parse(&args);
        assert!(validate_cli_options(&options).is_err(), "{args:?}");
    }
}

#[test]
fn tts_model_bridge_flags_require_a_multimodal_route() {
    let parse = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(ToString::to_string).collect();
        parse_cli_options(&args).unwrap()
    };

    let valid = parse(&[
        "rmi",
        "--model",
        "m.gguf",
        "--mmproj",
        "mm.gguf",
        "--image",
        "frame.png",
        "--prompt",
        "describe",
        "--tts-model",
        "tts.gguf",
        "--tts-mmproj",
        "tts-mm.gguf",
    ]);
    assert!(validate_cli_options(&valid).is_ok());

    for args in [
        vec![
            "rmi",
            "--model",
            "m.gguf",
            "--image",
            "frame.png",
            "--tts-model",
            "tts.gguf",
        ],
        vec![
            "rmi",
            "--model",
            "m.gguf",
            "--tts-mmproj",
            "tts-mm.gguf",
            "--image",
            "frame.png",
        ],
        vec![
            "rmi",
            "--model",
            "m.gguf",
            "--prompt",
            "hi",
            "--tts-model",
            "tts.gguf",
            "--tts-mmproj",
            "tts-mm.gguf",
        ],
    ] {
        let options = parse(&args);
        assert!(validate_cli_options(&options).is_err(), "{args:?}");
    }
}

#[test]
fn tts_languages_match_cli_and_oracle_aliases() {
    for (input, expected) in [
        (None, "english"),
        (Some("cn"), "chinese"),
        (Some("zh"), "chinese"),
        (Some("chinese"), "chinese"),
        (Some("en"), "english"),
        (Some("english"), "english"),
        (Some("ge"), "german"),
        (Some("de"), "german"),
        (Some("german"), "german"),
        (Some("it"), "italian"),
        (Some("italian"), "italian"),
        (Some("po"), "portuguese"),
        (Some("pt"), "portuguese"),
        (Some("portuguese"), "portuguese"),
        (Some("sp"), "spanish"),
        (Some("es"), "spanish"),
        (Some("spanish"), "spanish"),
        (Some("ja"), "japanese"),
        (Some("japanese"), "japanese"),
        (Some("ko"), "korean"),
        (Some("korean"), "korean"),
        (Some("fr"), "french"),
        (Some("french"), "french"),
        (Some("ru"), "russian"),
        (Some("russian"), "russian"),
    ] {
        assert_eq!(normalize_tts_language(input).unwrap(), expected);
    }
    assert!(normalize_tts_language(Some("auto"))
        .unwrap_err()
        .contains("TTS language"));
}

#[test]
fn breeze_instruction_is_valid_without_edit_and_temperature_alias_parses() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--tts",
        "--model",
        "breeze.gguf",
        "--mmproj",
        "codec.gguf",
        "--prompt",
        "你好",
        "--out",
        "output.wav",
        "--instruction",
        "温柔的女声",
        "--temperature",
        "0",
    ]))
    .unwrap();
    assert!(validate_cli_options(&options).is_ok());
    assert_eq!(options.temperature, Some(0.0));
    assert!(options.audio.is_none());
}

#[test]
fn breeze_cfg_scale_parses_and_rejects_invalid_values_or_other_modes() {
    let base = [
        "rmi",
        "--tts",
        "--model",
        "breeze.gguf",
        "--mmproj",
        "codec.gguf",
        "--prompt",
        "你好",
        "--out",
        "output.wav",
    ];
    for value in ["0", "-1", "NaN", "inf"] {
        let mut values = base.to_vec();
        values.extend(["--cfg-scale", value]);
        let options = parse_cli_options(&args(&values)).unwrap();
        assert!(validate_cli_options(&options)
            .unwrap_err()
            .contains("--cfg-scale"));
    }
    let mut values = base.to_vec();
    values.extend(["--cfg-scale", "3"]);
    let options = parse_cli_options(&args(&values)).unwrap();
    assert_eq!(options.cfg_scale, Some(3.0));
    assert!(validate_cli_options(&options).is_ok());
    let options = parse_cli_options(&args(&["rmi", "--cfg-scale", "3"])).unwrap();
    assert!(validate_cli_options(&options).is_err());
    assert!(parse_cli_options(&args(&["rmi", "--cfg-scale"])).is_err());
    let mut values = base.to_vec();
    values.extend(["--top-k", "50", "--top-p", "0.9"]);
    let options = parse_cli_options(&args(&values)).unwrap();
    assert_eq!(options.top_k, Some(50));
    assert_eq!(options.top_p, Some(0.9));
    assert!(validate_cli_options(&options).is_ok());
    for (flag, value) in [
        ("--top-k", "-1"),
        ("--top-p", "bad"),
        ("--temperature", "bad"),
    ] {
        assert!(parse_cli_options(&args(&["rmi", flag, value])).is_err());
    }
}

#[test]
fn ernie_image_cfg_scale_accepts_complete_components_and_rejects_nan() {
    let base = [
        "rmi",
        "--model",
        "ernie-image.gguf",
        "--text-encoder",
        "ministral.gguf",
        "--vae",
        "flux2.gguf",
        "--prompt",
        "a cat",
        "--out",
        "cat.png",
    ];
    for (scale, valid) in [("5", true), ("1", true), ("NaN", false), ("0", false)] {
        let mut values = base.to_vec();
        values.extend(["--cfg-scale", scale]);
        let options = parse_cli_options(&args(&values)).unwrap();
        assert_eq!(validate_cli_options(&options).is_ok(), valid);
    }
}

#[test]
fn asr_cli_rejects_conflicting_modes_before_model_load() {
    let mut options = asr_cli_options();
    options.dump_logits = true;
    assert!(validate_cli_options(&options)
        .unwrap_err()
        .contains("--dump-logits"));

    let mut options = asr_cli_options();
    options.bench = true;
    assert!(validate_cli_options(&options)
        .unwrap_err()
        .contains("--bench"));

    let mut options = asr_cli_options();
    options.profile = true;
    assert!(validate_cli_options(&options)
        .unwrap_err()
        .contains("--profile"));

    let mut options = asr_cli_options();
    options.temperature = Some(0.1);
    assert!(validate_cli_options(&options).is_ok());

    let mut options = asr_cli_options();
    options.max_tokens = Some(0);
    assert!(validate_cli_options(&options)
        .unwrap_err()
        .contains("--max-tokens"));

    let mut options = asr_cli_options();
    options.audio = None;
    options.language = Some("English".into());
    assert!(validate_cli_options(&options)
        .unwrap_err()
        .contains("--language"));

    let mut options = asr_cli_options();
    options.prompt = Some("domain context".into());
    assert!(validate_cli_options(&options).is_ok());

    let args = ["rmi".to_string(), "--audio".to_string()];
    assert!(parse_cli_options(&args).unwrap_err().contains("--audio"));
}

#[test]
fn gemma4_media_requires_mmproj() {
    // `--audio` WITHOUT `--mmproj` is legal here since standalone ASR support
    // landed (sensevoice-small / paraformer take --audio directly). This
    // validate layer has no access to the arch string, so it cannot tell
    // "gemma4 + audio" (encoder+LLM split, needs --mmproj) from
    // "sensevoice + audio" (standalone ASR, must NOT have --mmproj). The
    // mmproj requirement for the gemma4 path is enforced by the dispatcher
    // in `app::asr`, where the arch is known — see validate.rs:198-201.
    let parse = |values: &[&str]| parse_cli_options(&args(values)).unwrap();
    assert!(validate_cli_options(&parse(&[
        "rmi",
        "--model",
        "gemma.gguf",
        "--audio",
        "a.wav",
        "--prompt",
        "x",
    ]))
    .is_ok());
    assert!(validate_cli_options(&parse(&[
        "rmi",
        "--model",
        "gemma.gguf",
        "--mmproj",
        "mm.gguf",
        "--image",
        "a.png",
        "--audio",
        "a.wav",
        "--prompt",
        "x",
    ]))
    .is_ok());
    // Self-contained BGE visual models need no projector. Media embeddings
    // defer that requirement until the dispatcher can inspect the source.
    assert!(validate_cli_options(&parse(&[
        "rmi",
        "--model",
        "gemma.gguf",
        "--embedding",
        "--image",
        "a.png",
    ]))
    .is_ok());
    assert!(validate_cli_options(&parse(&[
        "rmi",
        "--model",
        "gemma.gguf",
        "--video",
        "a.mp4",
    ]))
    .is_err());
}

#[test]
fn asr_cli_rejects_empty_and_flag_shaped_values() {
    for args in [
        vec!["rmi", "--audio", ""],
        vec!["rmi", "--audio", "--image", "missing.png"],
        vec!["rmi", "--audio", "--language", "English"],
    ] {
        let args: Vec<String> = args.into_iter().map(str::to_string).collect();
        assert!(parse_cli_options(&args).unwrap_err().contains("--audio"));
    }

    let args: Vec<String> = ["rmi", "--audio", "missing.wav", "--language", "--prompt"]
        .into_iter()
        .map(str::to_string)
        .collect();
    assert!(parse_cli_options(&args).unwrap_err().contains("--language"));

    let args: Vec<String> = ["rmi", "-recording.wav", "--language", "English"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let options = parse_cli_options(&args).unwrap();
    assert_eq!(options.audio.as_deref(), Some(Path::new("-recording.wav")));
    assert_eq!(options.language.as_deref(), Some("English"));

    let args: Vec<String> = [
        "rmi",
        "missing.wav",
        "--mmproj",
        "missing-mmproj.gguf",
        "--language",
        "",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    let options = parse_cli_options(&args).unwrap();
    assert!(validate_cli_options(&options).is_ok());
    assert!(
        normalize_language(transcription_options(&options).language.as_deref())
            .unwrap()
            .is_none()
    );
}

#[test]
fn asr_cli_defaults_are_greedy_and_256_tokens() {
    let mut options = asr_cli_options();
    options.language = Some("auto".into());
    options.prompt = Some("domain context".into());

    let (max_tokens, temperature) = resolve_cli_generation_options(&options);
    assert_eq!(max_tokens, 256);
    assert_eq!(temperature, 0.0);
    let transcription = transcription_options(&options);
    assert_eq!(transcription.language, None);
    assert_eq!(transcription.prompt.as_deref(), Some("domain context"));
    assert_eq!(transcription.max_new_tokens, 256);
    assert!(normalize_language(Some("auto")).is_err());

    let args = [
        "rmi".to_string(),
        "--audio".to_string(),
        "missing.wav".to_string(),
        "--n-gen".to_string(),
        "7".to_string(),
    ];
    assert_eq!(parse_cli_options(&args).unwrap().max_tokens, Some(7));

    let args = [
        "rmi".to_string(),
        "--unknown".to_string(),
        "--prompt".to_string(),
        "hello".to_string(),
    ];
    let text = parse_cli_options(&args).unwrap();
    assert_eq!(text.prompt.as_deref(), Some("hello"));
    assert_eq!(resolve_cli_generation_options(&text), (128, 0.6));
}

#[test]
fn omni_embedding_accepts_exactly_one_media_kind() {
    let image = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "text.gguf",
        "--embedding",
        "--mmproj",
        "vision.gguf",
        "--image",
        "image.png",
        "--prompt",
        "Document: caption",
    ]))
    .unwrap();
    assert!(validate_cli_options(&image).is_ok());

    let video = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "text.gguf",
        "--embedding",
        "--mmproj",
        "vision.gguf",
        "--video",
        "video.mp4",
        "--prompt",
        "Document: clip",
    ]))
    .unwrap();
    assert_eq!(video.video.as_deref(), Some(Path::new("video.mp4")));
    assert!(validate_cli_options(&video).is_ok());

    let audio = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "text.gguf",
        "--embedding",
        "--mmproj",
        "audio.gguf",
        "--audio",
        "audio.flac",
        "--prompt",
        "Document: sound",
    ]))
    .unwrap();
    assert!(validate_cli_options(&audio).is_ok());

    for argv in [
        [
            "rmi",
            "--embedding",
            "--mmproj",
            "m.gguf",
            "--image",
            "i.png",
            "--video",
            "v.mp4",
        ]
        .as_slice(),
        [
            "rmi",
            "--embedding",
            "--mmproj",
            "m.gguf",
            "--video",
            "v.mp4",
            "--audio",
            "a.wav",
        ]
        .as_slice(),
        [
            "rmi",
            "--embedding",
            "--mmproj",
            "m.gguf",
            "--image",
            "i.png",
            "--audio",
            "a.wav",
        ]
        .as_slice(),
    ] {
        let error = validate_cli_options(&parse_cli_options(&args(argv)).unwrap()).unwrap_err();
        assert!(
            error.contains("one of --image, --video, or --audio"),
            "{argv:?}: {error}"
        );
    }
}

#[test]
fn generative_video_requires_mmproj_and_media_is_exclusive() {
    let video = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "text.gguf",
        "--mmproj",
        "vision.gguf",
        "--video",
        "video.mp4",
    ]))
    .unwrap();
    assert!(validate_cli_options(&video).is_ok());

    let missing_mmproj = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "text.gguf",
        "--video",
        "video.mp4",
    ]))
    .unwrap();
    assert!(validate_cli_options(&missing_mmproj)
        .unwrap_err()
        .contains("--mmproj"));
}

#[test]
fn text_embedding_does_not_bypass_language_validation() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--embedding",
        "--prompt",
        "query",
        "--language",
        "English",
    ]))
    .unwrap();

    let error = validate_cli_options(&options).unwrap_err();
    assert_eq!(error, "--language requires --audio");
}

#[test]
fn transcript_mode_requires_audio_and_is_rejected_by_enhance() {
    let options = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "model.gguf",
        "--transcript-mode",
        "clean",
    ]))
    .unwrap();
    assert_eq!(
        validate_cli_options(&options).unwrap_err(),
        "--transcript-mode requires --audio"
    );

    let error = parse_cli_options(&args(&[
        "rmi",
        "--enhance",
        "--model",
        "model",
        "--audio",
        "speech.wav",
        "--transcript-mode",
        "clean",
    ]))
    .unwrap_err();
    assert!(error.contains("--enhance"));

    let options = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "model.gguf",
        "--laya-request",
        "request.json",
        "--audio",
        "speech.wav",
        "--transcript-mode",
        "clean",
    ]))
    .unwrap();
    let error = validate_cli_options(&options).unwrap_err();
    assert!(error.contains("--transcript-mode"));
}

#[test]
fn legacy_cli_parser_and_dispatch_semantics_are_preserved() {
    type Check = fn(&CliOptions) -> bool;
    let parse = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(ToString::to_string).collect();
        parse_cli_options(&args).unwrap()
    };
    let cases: &[(&[&str], &str, Check)] = &[
        (&["rmi", "--embedding", "--prompt", "x"], "embedding", |o| {
            o.embedding && o.prompt.as_deref() == Some("x")
        }),
        (&["rmi", "--image", "image.png"], "image", |o| {
            o.image.as_deref() == Some(Path::new("image.png"))
        }),
        (&["rmi", "--mmproj", "projector.gguf"], "mmproj", |o| {
            o.mmproj.as_deref() == Some(Path::new("projector.gguf"))
        }),
        (&["rmi", "--model", "model.gguf"], "interactive", |o| {
            o.prompt.is_none() && o.image.is_none() && o.mmproj.is_none()
        }),
        (
            &["rmi", "positional", "--prompt", "x"],
            "unknown/positional",
            |o| o.prompt.as_deref() == Some("x"),
        ),
        (&["rmi"], "text defaults", |o| {
            resolve_cli_generation_options(o) == (128, 0.6)
        }),
        (&["rmi", "--max-tokens", "bad"], "malformed max", |o| {
            o.max_tokens == Some(128)
        }),
        (&["rmi", "--n-gen", "bad"], "malformed n-gen", |o| {
            o.max_tokens == Some(128)
        }),
        (&["rmi", "--temp", "bad"], "malformed temp", |o| {
            o.temperature == Some(0.6) && o.invalid_temperature
        }),
        (&["rmi", "--threads", "bad"], "malformed threads", |o| {
            o.threads == 0 && o.invalid_threads
        }),
        (&["rmi", "--kv-cache", "f32"], "F32 KV", |o| {
            o.kv_format == KvFormat::F32
        }),
        (&["rmi", "--kv-cache", "bad"], "fallback F16 KV", |o| {
            o.kv_format == KvFormat::F16
        }),
        (
            &[
                "rmi",
                "--model",
                "",
                "--prompt",
                "",
                "--max-tokens",
                "",
                "--temp",
                "",
                "--threads",
                "",
                "--kv-cache",
                "",
                "--mmproj",
                "",
                "--image",
                "",
            ],
            "empty legacy values",
            |o| {
                o.model.as_os_str().is_empty()
                    && o.prompt.as_deref() == Some("")
                    && o.max_tokens == Some(128)
                    && o.temperature == Some(0.6)
                    && o.invalid_temperature
                    && o.threads == 0
                    && o.invalid_threads
                    && o.kv_format == KvFormat::F16
                    && o.mmproj.as_deref() == Some(Path::new(""))
                    && o.image.as_deref() == Some(Path::new(""))
            },
        ),
    ];
    for (args, name, check) in cases {
        assert!(check(&parse(args)), "{name}");
    }

    let absent: &[(&str, Check)] = &[
        ("--model", |o| o.model.as_os_str().is_empty()),
        ("--prompt", |o| o.prompt.is_none()),
        ("--max-tokens", |o| o.max_tokens.is_none()),
        ("--n-gen", |o| o.max_tokens.is_none()),
        ("--temp", |o| {
            o.temperature.is_none() && o.invalid_temperature
        }),
        ("--threads", |o| o.threads == 0 && o.invalid_threads),
        ("--kv-cache", |o| o.kv_format == KvFormat::F32),
        ("--mmproj", |o| o.mmproj.is_none()),
        ("--image", |o| o.image.is_none()),
    ];
    for (flag, check) in absent {
        assert!(check(&parse(&["rmi", flag])), "absent {flag}");
    }
    assert!(parse_cli_options(&["rmi".into(), "--embedding-output".into()]).is_err());

    for (value, expected) in [
        ("0", 0.0),
        ("-1", -1.0),
        ("NaN", f32::NAN),
        ("inf", f32::INFINITY),
        ("-inf", f32::NEG_INFINITY),
    ] {
        let options = parse(&["rmi", "--temp", value]);
        let actual = options.temperature.unwrap();
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual, expected);
        }
        assert!(!options.invalid_temperature);
        assert!(validate_cli_options(&options).is_ok());
    }
    let options = parse(&["rmi", "--temp", "bad", "--temp", "0.7"]);
    assert_eq!(options.temperature, Some(0.7));
    assert!(options.invalid_temperature);
    let options = parse(&["rmi", "--threads", "bad", "--threads", "4"]);
    assert_eq!(options.threads, 4);
    assert!(options.invalid_threads);
}

#[test]
fn wevisone_cli_validates_mode_and_preserves_generation_options() {
    let base = [
        "rmi",
        "--model",
        "text.gguf",
        "--mmproj",
        "vision.gguf",
        "--wevisone-request",
        "request.json",
    ];
    let mut values = base.to_vec();
    values.extend([
        "--max-tokens",
        "1",
        "--temp",
        "0.7",
        "--repetition-penalty",
        "1.2",
        "--prefill-batch-size",
        "1",
        "--max-context",
        "256",
        "--kv-cache",
        "f16",
    ]);
    let options = parse_cli_options(&args(&values)).unwrap();
    validate_cli_options(&options).unwrap();
    let prediction = crate::models::wevisone_vl::PredictionOptions::from_cli(&options).unwrap();
    assert_eq!(prediction.max_new_tokens, 1);
    assert_eq!(prediction.temperature, 0.7);
    assert_eq!(prediction.repetition_penalty, 1.2);
    assert_eq!(prediction.prefill_batch_size, 1);
    assert_eq!(prediction.max_context, 256);
    assert_eq!(prediction.kv_format, KvFormat::F16);
    for extra in ["--dry-run", "--qwen-image-turbo", "--jev", "--dump-logits"] {
        let mut values = base.to_vec();
        values.push(extra);
        assert!(validate_cli_options(&parse_cli_options(&args(&values)).unwrap()).is_err());
    }
}

#[test]
fn wevisone_decoder_requires_a_wevisone_request() {
    let mut values = vec![
        "rmi",
        "--model",
        "text.gguf",
        "--mmproj",
        "vision.gguf",
        "--wevisone-decoder",
        "decoder.gguf",
    ];
    let options = parse_cli_options(&args(&values)).unwrap();
    let error = validate_cli_options(&options).unwrap_err();
    assert!(error.contains("--wevisone-decoder requires --wevisone-request"));
    values.push("--wevisone-request");
    values.push("request.json");
    let options = parse_cli_options(&args(&values)).unwrap();
    assert!(validate_cli_options(&options).is_ok());
}

#[test]
fn wevisone_decoder_is_allowed_in_server_mode() {
    // The server owns /v1/prediction and takes the decoder from
    // --wevisone-decoder without a request file.
    let options = parse_cli_options(&args(&[
        "rmi",
        "--serve",
        "--model",
        "text.gguf",
        "--mmproj",
        "vision.gguf",
        "--wevisone-decoder",
        "decoder.gguf",
    ]))
    .unwrap();
    assert!(options.serve);
    assert!(validate_cli_options(&options).is_ok());
}

#[test]
fn kv_cache_is_only_rejected_when_the_user_asked_for_it() {
    let mut options = CliOptions::default();
    assert!(!options.kv_format_explicit);
    assert_eq!(options.kv_format, KvFormat::F32);
    let options = parse_cli_options(&args(&["rmi", "--kv-cache", "f32"])).unwrap();
    assert!(options.kv_format_explicit);
    assert_eq!(options.kv_format, KvFormat::F32);
}

/// The flags each mode accepted before the flag table existed, written out
/// here so the table is compared against the behaviour it replaced rather
/// than against itself.
///
/// The decision mode's list is the effective one — its own check lives in
/// `app::decision::validate_options`, which used to hold a fourth copy of
/// the shared flags.
const LEGACY_MODE_FLAGS: &[(Mode, &[&str])] = &[
    (
        Mode::Enhance,
        &[
            "--model",
            "--audio",
            "--out",
            "--threads",
            "--enhance",
            "--compute",
            "--gpu",
            "--overwrite",
            "--serve",
        ],
    ),
    (
        Mode::SystemOne,
        &[
            "--model",
            "--threads",
            "--adapter",
            "--system-one-request",
            "--compute",
            "--gpu",
        ],
    ),
    (
        Mode::Decision,
        &[
            "--model",
            "--threads",
            "--compute",
            "--gpu",
            "--max-context",
            "--decision-thinker",
            "--decision-request",
        ],
    ),
];

/// Every flag any mode lists, so the matrix below covers the flags that
/// belong to the other modes too.
fn every_listed_flag() -> Vec<&'static str> {
    let mut flags: Vec<&'static str> = LEGACY_MODE_FLAGS
        .iter()
        .flat_map(|(_, flags)| flags.iter().copied())
        .collect();
    flags.sort_unstable();
    flags.dedup();
    flags
}

/// The mode × flag matrix: the table takes exactly the flags each mode
/// took before.
#[test]
fn the_flag_table_matches_the_flags_each_mode_accepted() {
    for (mode, flags) in LEGACY_MODE_FLAGS {
        for flag in every_listed_flag() {
            assert_eq!(
                flag_is_allowed_for(flag, *mode),
                flags.contains(&flag),
                "{mode:?} and {flag}"
            );
        }
    }
}

/// The table lists each flag once, so a flag cannot end up with two
/// different values.
#[test]
fn the_flag_table_lists_each_flag_once() {
    let mut names: Vec<&str> = super::parse::FLAG_RULES
        .iter()
        .map(|rule| rule.name)
        .collect();
    let count = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), count, "the flag table lists a flag twice");
}

/// Every mode takes the flags the modes share.
#[test]
fn every_mode_takes_the_shared_flags() {
    for base in [
        vec!["rmi", "--enhance", "--model", "m.gguf"],
        vec!["rmi", "--decision-request", "req.json", "--model", "m.gguf"],
        vec![
            "rmi",
            "--system-one-request",
            "req.json",
            "--model",
            "m.gguf",
        ],
    ] {
        for extra in [
            vec!["--threads", "2"],
            vec!["--compute", "cpu"],
            vec!["--gpu"],
        ] {
            let values: Vec<&str> = base.iter().chain(extra.iter()).copied().collect();
            parse_cli_options(&args(&values)).unwrap_or_else(|error| panic!("{values:?}: {error}"));
        }
    }
}

/// A mode rejects the flags that belong to another mode.
#[test]
fn a_mode_rejects_the_flags_of_another_mode() {
    for (base, flag, value) in [
        (
            vec!["rmi", "--enhance", "--model", "m.gguf"],
            "--adapter",
            "vela",
        ),
        (
            vec![
                "rmi",
                "--system-one-request",
                "req.json",
                "--model",
                "m.gguf",
            ],
            "--audio",
            "a.wav",
        ),
        (
            vec![
                "rmi",
                "--system-one-request",
                "req.json",
                "--model",
                "m.gguf",
            ],
            "--max-context",
            "128",
        ),
        (
            vec!["rmi", "--decision-request", "req.json", "--model", "m.gguf"],
            "--adapter",
            "vela",
        ),
    ] {
        let mut values = base.clone();
        values.push(flag);
        values.push(value);
        let error = parse_cli_options(&args(&values)).unwrap_err();
        assert!(
            error.contains("cannot be combined with"),
            "{values:?}: {error}"
        );
    }
}

#[test]
fn rejects_conflicting_modes_sizes_and_server_only_input_sources() {
    for (extra, server) in [
        (vec!["--jev"], false),
        (vec!["--resolution", "32"], false),
        (vec!["--cfg", "1", "--guidance", "2"], false),
        (vec!["--prompt", "sprite"], true),
        (vec!["--input", "local.json"], true),
        (vec!["--temperature", "NaN"], false),
    ] {
        let args: Vec<_> = ["rmi", "--model", "tessera.gguf"]
            .into_iter()
            .chain(extra)
            .map(String::from)
            .collect();
        let cli = crate::app::parse_cli_options(&args).unwrap();
        assert!(super::tessera_options(&cli, server).is_err());
    }
}

#[test]
fn minicpmo_speech_and_duplex_share_the_bundle_only() {
    let check = |flags: &[&str]| {
        let mut values = vec![
            "rmi",
            "--model",
            "omni.gguf",
            "--tts-model",
            "tts.gguf",
            "--tts-mmproj",
            "not-a-real-bundle",
        ];
        values.extend_from_slice(flags);
        validate_cli_options(&parse_cli_options(&args(&values))?)
    };
    let live = ["--audio-mmproj", "mic.gguf", "--duplex"];
    check(&live).unwrap();
    check(&["--audio-mmproj", "mic.gguf", "--serve"]).unwrap();
    check(&["--tts", "--prompt", "Hello", "--out", "read.wav"]).unwrap();
    check(&[
        "--tts",
        "--prompt",
        "Hello",
        "--audio-mmproj",
        "mic.gguf",
        "--ref-audio",
        "voice.wav",
        "--out",
        "read.wav",
    ])
    .unwrap();
    check(&[
        "--mmproj",
        "frame.gguf",
        "--image",
        "red.png",
        "--prompt",
        "Color?",
        "--out",
        "reply.wav",
    ])
    .unwrap();
    assert!(check(&["--duplex"]).is_err());
    assert!(check(&[
        "--duplex",
        "--audio-mmproj",
        "mic.gguf",
        "--prompt",
        "Hello"
    ])
    .is_err());
    assert!(check(&["--duplex", "--audio-mmproj", "mic.gguf", "--out", "a.wav"]).is_err());
    let pair = [
        "rmi",
        "--model",
        "llm.gguf",
        "--tts-model",
        "voice.gguf",
        "--tts-mmproj",
        "dir",
    ];
    for flags in [
        &live[..],
        &["--tts", "--prompt", "Hello", "--out", "read.wav"],
        &["--prompt", "Hello", "--out", "reply.wav"],
        &["--serve", "--audio-mmproj", "mic.gguf"],
    ] {
        let options = parse_cli_options(&args(&[&pair[..], flags].concat())).unwrap();
        validate_cli_options(&options).unwrap();
        assert!(options.validate_postprocessor().is_err());
    }
}

#[test]
fn edgeinstant_voice_cli_routes_and_conflicts() {
    let parse = |flags: &[&str]| {
        let mut values = vec![
            "rmi",
            "--model",
            "thinker.gguf",
            "--edgeinstant-voice",
            "voice.gguf",
        ];
        values.extend_from_slice(flags);
        let options = parse_cli_options(&args(&values))?;
        validate_cli_options(&options)
    };
    parse(&["--mmproj", "media.gguf", "--duplex"]).unwrap();
    parse(&[
        "--mmproj",
        "media.gguf",
        "--tts",
        "--prompt",
        "hello",
        "--out",
        "test.wav",
    ])
    .unwrap();
    parse(&["--prompt", "hello", "--out", "test.wav"]).unwrap();
    for flags in [
        vec!["--duplex"],
        vec![
            "--mmproj",
            "media.gguf",
            "--tts",
            "--out",
            "speech.wav",
            "--prompt",
            "hello",
            "--temp",
            "0.5",
        ],
        vec!["--mmproj", "media.gguf", "--duplex", "--prompt", "bad"],
        vec!["--tts", "--prompt", "hello", "--out", "speech.wav"],
        vec!["--prompt", "hello"],
        vec!["--out", "test.wav", "--jev"],
    ] {
        assert!(parse(&flags).is_err(), "{flags:?}");
    }
    assert!(parse_cli_options(&args(&["rmi", "--edgeinstant-voice"])).is_err());
}

#[test]
fn the_text_guard_flag_parses_and_is_off_unless_given() {
    let without =
        parse_cli_options(&args(&["rmi", "--model", "m.gguf", "--audio", "a.wav"])).unwrap();
    assert!(!without.no_text_guard);
    let with = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "m.gguf",
        "--audio",
        "a.wav",
        "--no-text-guard",
    ]))
    .unwrap();
    assert!(with.no_text_guard);
}

#[test]
fn the_json_grammar_flag_parses_and_is_off_unless_given() {
    let without =
        parse_cli_options(&args(&["rmi", "--model", "m.gguf", "--audio", "a.wav"])).unwrap();
    assert!(!without.no_json_grammar);
    let with = parse_cli_options(&args(&[
        "rmi",
        "--model",
        "m.gguf",
        "--audio",
        "a.wav",
        "--no-json-grammar",
    ]))
    .unwrap();
    assert!(with.no_json_grammar);
}

#[test]
fn wall_brain_keeps_repeated_camera_views_in_order() {
    let args = ["rmi", "--image", "start.png", "--image", "current.png"].map(String::from);
    let opts = parse_cli_options(&args).unwrap();
    assert_eq!(
        opts.previous_images,
        [std::path::PathBuf::from("start.png")]
    );
    assert_eq!(opts.image.unwrap(), std::path::PathBuf::from("current.png"));
}

#[test]
fn wall_brain_can_detect_extra_videos_without_changing_the_legacy_path() {
    let args = ["rmi", "--video", "first.mp4", "--video", "last.mp4"].map(String::from);
    assert!(!parse_cli_options(&args[..3]).unwrap().multiple_videos);
    let opts = parse_cli_options(&args).unwrap();
    assert!(opts.multiple_videos);
    assert_eq!(opts.video.unwrap(), std::path::PathBuf::from("last.mp4"));
}
