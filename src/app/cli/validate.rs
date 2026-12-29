use super::options::{
    dreamx_cli_options, qwen_drive_cli_options, yue2_cli_options, z_image_cli_options_with_sampling,
};
use super::types::{normalize_tts_language, CliOptions};
use crate::ops::generation_runtime::RankedSampling;

pub fn validate_cli_options(options: &CliOptions) -> Result<(), String> {
    validate_cli_options_with_sampling(options, RankedSampling::NONE)
}

/// A known capability (including `RankedSampling::NONE`) is checked here.
/// Pass `None` only for text generation that checks the selected decoder
/// after loading. Range and task checks still run before loading.
pub fn validate_cli_options_with_sampling(
    options: &CliOptions,
    sampling: impl Into<Option<RankedSampling>>,
) -> Result<(), String> {
    let sampling = sampling.into();
    // The world-action mode owns its own flags, so it is checked before the
    // other task modes: a world-action request must be refused by the
    // world-action validator, not answered by another mode's rules.
    if options.world_action_request.is_some() {
        return crate::app::world_action::validate_flags(options, options.serve);
    }
    if options.world_action_components.is_some() {
        return Err("--world-action-components requires Motubrain world-action inference".into());
    }
    if options.video_solver.is_some() || options.video_shift.is_some() {
        return Err(
            "--video-solver and --video-shift require a supported text-to-video model".into(),
        );
    }
    if options.tts
        && options.edgeinstant_voice.is_some()
        && options
            .temperature
            .is_some_and(|temp| temp != 0. && temp != 0.9)
    {
        return Err("EdgeInstant --tts supports --temp 0 (greedy) or 0.9 (sampling)".into());
    }
    if options.duplex {
        let token2wav = options.has_token2wav();
        let missing_components = if token2wav {
            options.audio_mmproj.is_none() || options.edgeinstant_voice.is_some()
        } else {
            options.edgeinstant_voice.is_none()
                || options.mmproj.is_none()
                || options.temperature.is_some()
                || options.seed.is_some()
        };
        if missing_components
            || options.prompt.is_some()
            || options.serve
            || options.tts
            || options.top_k.is_some()
            || options.top_p.is_some()
            || options.audio.is_some()
            || options.image.is_some()
            || options.video.is_some()
            || options.out.is_some()
            || options.max_tokens.is_some()
        {
            if token2wav {
                return Err("Token2Wav --duplex reads microphone events from stdin and requires --audio-mmproj".into());
            }
            return Err("--duplex reads JSONL from stdin and requires --model, --mmproj and --edgeinstant-voice only for the model components. Configure generation through session.update".into());
        }
    }
    if options.edgeinstant_voice.is_some()
        && (options.jev
            || options.image_upscale
            || options.tts && (options.top_p.is_some() || options.top_k.is_some())
            || options.tts_model.is_some()
            || options.tts_mmproj.is_some()
            || options.thinking == Some(true)
            || options.voice.is_some()
            || options.edit
            || options.speed.is_some()
            || options.ref_audio.is_some()
            || options.language.is_some()
            || options.instruction.is_some()
            || options.pronunciations.is_some()
            || options.realtime_vad.is_some()
            || options.embedding
            || options.rerank
            || options.serve && options.tts
            || !options.serve && !options.duplex && options.out.is_none())
    {
        return Err("EdgeInstant voice requires --out <wav> in CLI mode and cannot be combined with other speech components, thinking or scoring".into());
    }
    if options.model.is_dir() && crate::models::drama3::is_model(&options.model) {
        return crate::app::tts::drama3_options(options).map(|_| ());
    }
    if options.image_upscale {
        return crate::app::image_upscale::validate(options);
    }
    if options.video_request.is_some() {
        return Err("--video-request requires an Iris model and is available in the CLI".into());
    }
    // The Idol image-to-3D mode is selected by the model itself, so it has
    // to be checked before the mode dispatch below: a request that carries
    // `--image-to-3d` next to another task's flags must be refused, not
    // silently answered by the other mode.
    if crate::app::geometry::selected(options) {
        return crate::app::geometry::validate_options(options);
    }
    if options.geometry_mode.is_some() || options.num_gaussians.is_some() {
        return Err("--geometry-mode and --num-gaussians require --image-to-3d".into());
    }
    if crate::app::tts::is_underdog_woof_model(&options.model) {
        if !options.tts {
            return Err(
                "Underdog Woof requires --tts; it is an English speech synthesis model".into(),
            );
        }
        crate::app::tts::underdog_woof_request(options)?;
        if !options.serve
            && options
                .out
                .as_deref()
                .is_none_or(|path| path.as_os_str().is_empty())
        {
            return Err("--tts requires --out".into());
        }
        options.validate_compute_mode()?;
        return Ok(());
    }
    if options.enhance {
        if options.model.as_os_str().is_empty()
            || (!options.serve && (options.audio.is_none() || options.out.is_none()))
        {
            return Err(
                "--enhance requires --model, --audio and --out (server: --model only)".into(),
            );
        }
        if (options.serve && (options.audio.is_some() || options.out.is_some()))
            || options.system_one_request.is_some()
            || options.decision_request.is_some()
            || options.decision_thinker.is_some()
            || options.adapter.is_some()
            || options.jev
            || options.rerank
            || options.embedding
            || options.tts
            || options.yue2
            || options.dreamx
            || options.astronex
            || options.timestral_request.is_some()
            || options.laya_request.is_some()
            || options.wevisone_request.is_some()
            || options.wevisone_decoder.is_some()
            || options.mmproj.is_some()
            || options.image.is_some()
            || options.video.is_some()
            || options.prompt.is_some()
            || options.output.is_some()
            || options.vae.is_some()
            || options.text_encoder.is_some()
            || options.planner.is_some()
            || options.perception.is_some()
            || options.longcat_kind.is_some()
            || options.components.is_some()
            || options.input.is_some()
            || options.ref_audio.is_some()
            || options.source_audio.is_some()
            || options.edit
            || options.qwen_image_turbo
            || options.gliner2_decide
            || options.gliner2_boundary
            || options.clm_head.is_some()
            || options.temperature.is_some()
            || options.max_tokens.is_some()
            || options.top_k.is_some()
            || options.top_p.is_some()
            || options.thinking.unwrap_or(false)
            || options.dump_logits
            || options.bench
            || options.jinja
            || options.chat_template.is_some()
            || options.chat_template_file.is_some()
            || options.steps.is_some()
            || options.seed.is_some()
            || options.width.is_some()
            || options.height.is_some()
            || options.noise.is_some()
            || !options.references.is_empty()
            || options.cfg.is_some()
            || options.dry_run
            || options.instruction.is_some()
            || options.ref_text.is_some()
            || options.source_text.is_some()
            || options.target_text.is_some()
            || options.use_xvector_supplied
            || options.tts_model.is_some()
            || options.tts_mmproj.is_some()
            || options.qwen_omni_bf16.is_some()
            || options.srt
            || options.chunk_seconds.is_some()
            || options.vad.is_some()
            || options.jev_context.is_some()
            || !options.jev_questions.is_empty()
            || options.jev_positive.is_some()
            || options.jev_output_json
            || options.jev_multi
            || !options.jev_blocks.is_empty()
            || options.gliner2_schema.is_some()
            || options.rerank_query.is_some()
            || !options.rerank_documents.is_empty()
            || options.rerank_documents_file.is_some()
            || options.rerank_instruction.is_some()
            || options.rerank_max_tokens.is_some()
            || options.language.is_some()
            || options.transcript_mode.is_some()
        {
            return Err("--enhance cannot be combined with generation, JEV, other task modes or server-side --audio/--out".into());
        }
        // The mode validates itself. RE-USE runs its CPU path; VoxLock runs
        // CPU or its hybrid Vulkan path and validates strict Vulkan in the loader.
        return Ok(());
    }
    if options.decision_request.is_some() {
        return crate::app::decision::validate_options(options);
    }
    if options.decision_thinker.is_some() && !options.jev && !options.serve {
        return Err("--decision-thinker requires --decision-request, --jev or server mode".into());
    }
    if !options.tts && crate::models::pivo::matches_model(&options.model) {
        return Err("PiVo requires --tts; it is an English speech synthesis model".into());
    }
    if !options.tts
        && (options.speed.is_some()
            || options.pronunciations.is_some()
            || (options.voice.is_some() && options.tts_model.is_none()))
    {
        return Err("--voice/--speed require --tts (as does --pronunciations)".into());
    }
    if options
        .speed
        .is_some_and(|v| !v.is_finite() || !(0.5..=2.0).contains(&v))
    {
        return Err("--speed must be finite and between 0.5 and 2.0".into());
    }
    if options.adapter.is_some() && options.system_one_request.is_none() {
        return Err("--adapter requires --system-one-request".into());
    }
    if options.system_one_request.is_some() {
        if options.model.as_os_str().is_empty() {
            return Err("--system-one-request requires --model".into());
        }
        options.validate_compute_mode()?;
        if options.serve
            || options.enhance
            || options.jev
            || options.rerank
            || options.embedding
            || options.tts
            || options.yue2
            || options.dreamx
            || options.astronex
            || options.timestral_request.is_some()
            || options.laya_request.is_some()
            || options.wevisone_request.is_some()
            || options.wevisone_decoder.is_some()
            || options.prompt.is_some()
            || options.image.is_some()
            || options.video.is_some()
            || options.audio.is_some()
            || options.mmproj.is_some()
            || options.vae.is_some()
            || options.text_encoder.is_some()
            || options.out.is_some()
            || options.output.is_some()
            || options.qwen_image_turbo
            || options.dry_run
            || options.planner.is_some()
            || options.perception.is_some()
            || options.longcat_kind.is_some()
            || options.components.is_some()
            || options.input.is_some()
            || !options.references.is_empty()
            || options.noise.is_some()
            || options.width.is_some()
            || options.height.is_some()
            || options.cfg.is_some()
            || options.top_k.is_some()
            || options.top_p.is_some()
            || options.max_tokens.is_some()
            || options.max_context.is_some()
            || options.prefill_batch_size.is_some()
            || options.repetition_penalty.is_some()
            || options.temperature.is_some()
            || options.kv_format_explicit
            || options.bench
            || options.profile
            || options.dump_logits
            || options.thinking.unwrap_or(false)
            || options.jinja
            || options.chat_template.is_some()
            || options.chat_template_file.is_some()
        {
            return Err("--system-one-request cannot be combined with generation, media, server or other task options; put task inputs in the JSON request".into());
        }
        return Ok(());
    }
    if options.wevisone_request.is_some() {
        if options.model.as_os_str().is_empty() || options.mmproj.is_none() {
            return Err("--wevisone-request requires --model and --mmproj".into());
        }
        if options.jev
            || options.rerank
            || options.embedding
            || options.tts
            || options.yue2
            || options.dreamx
            || options.astronex
            || options.timestral_request.is_some()
            || options.laya_request.is_some()
            || options.prompt.is_some()
            || options.image.is_some()
            || options.video.is_some()
            || options.audio.is_some()
            || options.vae.is_some()
            || options.text_encoder.is_some()
            || options.out.is_some()
            || options.qwen_image_turbo
            || options.dry_run
            || options.planner.is_some()
            || options.perception.is_some()
            || options.longcat_kind.is_some()
            || options.noise.is_some()
            || options.width.is_some()
            || options.height.is_some()
            || options.cfg.is_some()
            || options.top_k.is_some()
            || options.top_p.is_some()
            || options.bench
            || options.dump_logits
            || options.thinking.unwrap_or(false)
            || options.jinja
            || options.chat_template.is_some()
            || options.chat_template_file.is_some()
        {
            return Err("--wevisone-request cannot be combined with other task modes".into());
        }
        return Ok(());
    }
    if options.wevisone_decoder.is_some() && !options.serve {
        // The pixel decoder only exists for the WeVisOne prediction
        // route. Without --wevisone-request it would be silently
        // ignored and the run would fail later with an unrelated
        // message from whichever text path was selected. The server
        // owns the same route and supplies the decoder there, so it
        // validates the components against the loaded model instead.
        return Err("--wevisone-decoder requires --wevisone-request".into());
    }
    if options.qwen_image_turbo {
        return Err("--qwen-image-turbo requires a Qwen-Image-2.1 DiT GGUF".into());
    }
    if options.timestral_request.is_some() {
        if options.model.as_os_str().is_empty() {
            return Err("--timestral-request requires --model".into());
        }
        if options.jev
            || options.rerank
            || options.embedding
            || options.tts
            || options.yue2
            || options.dreamx
            || options.astronex
            || options.astronex_frames.is_some()
            || options.laya_request.is_some()
            || options.prompt.is_some()
            || options.planner.is_some()
            || options.perception.is_some()
            || options.longcat_kind.is_some()
            || options.image.is_some()
            || options.audio.is_some()
            || options.video.is_some()
            || options.mmproj.is_some()
            || options.vae.is_some()
            || options.text_encoder.is_some()
            || options.out.is_some()
            || options.output.is_some()
        {
            return Err("--timestral-request is a forecasting mode; generation, media, server and other task modes are unsupported".into());
        }
        return Ok(());
    }
    if options.astronex || options.astronex_frames.is_some() {
        crate::app::cli::astronex_cli_options(options)?;
        return Ok(());
    }
    if options.width.is_some()
        || options.height.is_some()
        || options.cfg.is_some()
        || options.noise.is_some()
        || !options.references.is_empty()
    {
        // Qwen-Image-2.1 takes the same size and guidance flags, so the
        // model decides whether they belong to it. Mage-Flow and
        // Qwen-Image-2.1 are the two models with a size, a step count and
        // a guidance scale, and they spell the size and the guidance the
        // same way.
        if !is_qwen_image_2_1_model(&options.model) {
            return Err(
                "--width/--height/--cfg/--noise/--reference require a Mage-Flow model".into(),
            );
        }
    }
    if options.qwen_latent_width.is_some_and(|value| value == 0)
        || options.qwen_latent_height.is_some_and(|value| value == 0)
    {
        return Err("--qwen-latent-width and --qwen-latent-height must be positive".into());
    }
    if options
        .qwen_timestep
        .is_some_and(|value| !value.is_finite())
    {
        return Err("--qwen-timestep must be finite".into());
    }
    if options.gliner2_boundary {
        if !options.jev {
            return Err("--gliner2-boundary requires --jev".into());
        }
        if options.gliner2_decide {
            return Err("--gliner2-boundary and --gliner2-decide select different backends".into());
        }
        if options.clm_head.is_some() {
            return Err("--gliner2-boundary and --clm-head select different backends".into());
        }
    }
    if options.gliner2_decide {
        if !options.jev {
            return Err("--gliner2-decide requires --jev".into());
        }
        if options.clm_head.is_some() {
            return Err("--gliner2-decide and --clm-head select different backends".into());
        }
        if options.gliner2_schema.is_some() && options.jev_multi {
            return Err("--gliner2-schema cannot be combined with --jev-multi".into());
        }
    } else if options.gliner2_schema.is_some() && !options.gliner2_boundary {
        return Err("--gliner2-schema requires --gliner2-decide or --gliner2-boundary".into());
    }
    if options.laya_request.is_some() {
        if options.model.as_os_str().is_empty() {
            return Err("--laya-request requires --model".into());
        }
        if options.transcript_mode.is_some() {
            return Err("--transcript-mode is only supported by Cohere Transcribe 2".into());
        }
        if options.jev
            || options.prompt.is_some()
            || options.embedding
            || options.tts
            || options.yue2
        {
            return Err("--laya-request cannot be combined with generation, --jev, --embedding, --tts, or --yue2".into());
        }
        return Ok(());
    }
    if yue2_cli_options(options)?.is_some() {
        return Ok(());
    }
    if sampling.is_some_and(|sampling| {
        options.top_k.is_some() && sampling.top_k.is_none()
            || options.top_p.is_some() && sampling.top_p.is_none()
    }) && (!options.tts || options.edit)
    {
        // Breeze TTS handles these itself. Text generation with a deferred
        // capability checks all three overrides together at dispatch.
        return Err(
            "--top-k/--top-p are only honored by the Breeze TTS path (--tts without --edit)".into(),
        );
    }
    if options
        .top_p
        .is_some_and(|p| !p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return Err("--top-p must be finite and in (0, 1]".into());
    }
    if let Some(scale) = options.cfg_scale {
        let diffusion =
            options.text_encoder.is_some() && options.vae.is_some() && options.out.is_some();
        if (!options.tts || options.edit) && !diffusion {
            return Err("--cfg-scale requires Breeze --tts without --edit".into());
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err("--cfg-scale must be finite and greater than zero".into());
        }
    }
    if qwen_drive_cli_options(options)?.is_some() {
        return Ok(());
    }
    if dreamx_cli_options(options)?.is_some() {
        return Ok(());
    }
    if options.instruction.is_some() && !options.tts {
        return Err("--instruction requires --tts".into());
    }
    if !options.edit
        && (options.source_audio.is_some()
            || options.source_text.is_some()
            || options.target_text.is_some()
            || options.use_xvector_supplied)
    {
        return Err(
            "--source-audio, --source-text, --target-text, and --use-xvector require --tts --edit"
                .into(),
        );
    }
    if options.edit && !options.tts {
        return Err("--edit requires --tts".into());
    }
    if options.tts_model.is_some() != options.tts_mmproj.is_some() {
        return Err("--tts-model and --tts-mmproj must be supplied together".into());
    }
    if options.realtime_vad.is_some()
        && (!options.serve || options.tts || options.tts_model.is_none())
    {
        return Err(
            "--realtime-vad requires a Sophon server with --tts-model and --tts-mmproj".into(),
        );
    }
    if options.audio_mmproj.is_some() && options.mmproj.is_none() && !options.has_token2wav() {
        return Err("--audio-mmproj requires --mmproj with the vision component".into());
    }
    if options.jev && options.tts_model.is_some() {
        return Err("--tts-model cannot be combined with --jev".into());
    }
    z_image_cli_options_with_sampling(options, sampling)?;
    // The Omni -> TTS post-processor only runs inside the multimodal branch,
    // which needs media or a projector; without either (or with an incomplete
    // pair) the flags would be silently ignored.
    match (options.tts_model.is_some(), options.tts_mmproj.is_some()) {
        (true, false) | (false, true) => {
            return Err("--tts-model and --tts-mmproj must be given together".into());
        }
        (true, true)
            if !options.has_token2wav()
                && options.audio.is_none()
                && options.image.is_none()
                && options.video.is_none()
                && options
                    .mmproj
                    .as_deref()
                    .is_none_or(|path| path.as_os_str().is_empty()) =>
        {
            return Err("--tts-model/--tts-mmproj require multimodal media or --mmproj".into());
        }
        _ => {}
    }
    if options.tts {
        if options.model.as_os_str().is_empty() {
            return Err("--tts requires --model".into());
        }
        if !crate::models::pivo::matches_model(&options.model)
            && !options.has_token2wav()
            && options
                .mmproj
                .as_deref()
                .is_none_or(|path| path.as_os_str().is_empty())
        {
            return Err("--tts requires --mmproj".into());
        }
        if options
            .out
            .as_deref()
            .is_none_or(|path| path.as_os_str().is_empty())
        {
            return Err("--tts requires --out".into());
        }
        if options.max_tokens == Some(0) {
            return Err("--tts requires --max-tokens greater than 0".into());
        }
        if options.steps == Some(0) {
            return Err("--tts requires --steps greater than 0".into());
        }
        let conflict = if options.audio.is_some() {
            Some("--audio")
        } else if options.image.is_some() {
            Some("--image")
        } else if options.video.is_some() {
            Some("--video")
        } else if options.embedding {
            Some("--embedding")
        } else if options.dump_logits {
            Some("--dump-logits")
        } else if options.bench {
            Some("--bench")
        } else if options.profile {
            Some("--profile")
        } else {
            None
        };
        if let Some(conflict) = conflict {
            return Err(format!("--tts cannot be used with {conflict}"));
        }
        if options.edit {
            if options.source_audio.is_none() {
                return Err("--tts --edit requires --source-audio".into());
            }
            if options
                .instruction
                .as_deref()
                .is_none_or(|value| value.trim().is_empty())
            {
                return Err("--tts --edit requires a non-empty --instruction".into());
            }
            let conflict = if options.prompt.is_some() {
                Some("--prompt")
            } else if options.ref_audio.is_some() {
                Some("--ref-audio")
            } else if options.ref_text.is_some() {
                Some("--ref-text")
            } else if options.language.is_some() {
                Some("--language")
            } else {
                None
            };
            if let Some(conflict) = conflict {
                return Err(format!("--tts --edit cannot be used with {conflict}"));
            }
        } else {
            if options
                .prompt
                .as_deref()
                .is_none_or(|value| value.trim().is_empty())
            {
                return Err("--tts requires a non-empty --prompt".into());
            }
            normalize_tts_language(options.language.as_deref())?;
            if options.ref_text.is_some() && options.ref_audio.is_none() {
                return Err("--ref-text requires --ref-audio".into());
            }
        }
        return Ok(());
    }
    if (options.ref_audio.is_some() && !options.has_token2wav()) || options.ref_text.is_some() {
        return Err("--ref-audio/--ref-text require --tts".into());
    }
    let media_count = usize::from(options.image.is_some())
        + usize::from(options.video.is_some())
        + usize::from(options.audio.is_some());
    if options.embedding {
        if media_count > 1 {
            return Err("--embedding accepts only one of --image, --video, or --audio".into());
        }
        // A media embedding is fully handled by `main.rs`, which checks
        // `--mmproj` where it opens the projector and reports the failure
        // itself. Do not return here: this used to skip every check below,
        // including the dispatch-mode conflicts, so `--embedding --image
        // --rerank` got as far as loading a model instead of saying the two
        // modes conflict.
    } else if options.video.is_some() {
        if options
            .mmproj
            .as_deref()
            .is_none_or(|path| path.as_os_str().is_empty())
        {
            return Err("--video requires --mmproj".into());
        }
        return Ok(());
    }
    // ---- --rerank: cross-encoder query/document scoring ----
    // Mirrors the conflict structure of --tts / --audio / --embedding above:
    // a single dispatch mode wins; --rerank is mutually exclusive with the
    // other heavyweight modes. Lighter inspection flags (--bench / --profile)
    // are still allowed because they don't pick a forward path of their own.
    if options.rerank {
        if options.model.as_os_str().is_empty() {
            return Err("--rerank requires --model".into());
        }
        let conflict = if options.tts {
            Some("--tts")
        } else if options.embedding {
            Some("--embedding")
        } else if options.jev {
            Some("--jev")
        } else if options.dreamx {
            Some("--dreamx")
        } else if options.yue2 {
            Some("--yue2")
        } else if options.gliner2_decide {
            Some("--gliner2-decide")
        } else if options.clm_head.is_some() {
            Some("--clm-head")
        } else if options.dump_logits {
            Some("--dump-logits")
        } else if options.audio.is_some() {
            Some("--audio")
        } else if options.image.is_some() {
            Some("--image")
        } else if options.video.is_some() {
            Some("--video")
        } else {
            None
        };
        if let Some(conflict) = conflict {
            return Err(format!("--rerank cannot be combined with {conflict}"));
        }
        if options
            .rerank_query
            .as_deref()
            .is_none_or(|value| value.trim().is_empty())
        {
            return Err("--rerank requires --rerank-query <TEXT>".into());
        }
        if options.rerank_documents.is_empty() && options.rerank_documents_file.is_none() {
            return Err(
                "--rerank requires at least one document (use --rerank-doc <TEXT> repeatedly, \
                 or --rerank-documents <FILE>)"
                    .into(),
            );
        }
        return Ok(());
    }
    // An audio *embedding* is dispatched by `main.rs` and never reaches the ASR
    // path, so the checks below -- which treat `--audio` as audio generation and
    // treat `--embedding` as a conflicting mode with it -- do not apply. The old
    // unconditional `return Ok(())` covered this by also skipping the
    // dispatch-mode conflicts above; now the embedding block falls through, so
    // this has to be stated explicitly.
    if options.audio.is_none() || (options.embedding && media_count == 1) {
        return if options.language.is_some() {
            Err("--language requires --audio".into())
        } else if options.transcript_mode.is_some() {
            Err("--transcript-mode requires --audio".into())
        } else {
            Ok(())
        };
    }
    // --audio requires either --mmproj (for encoder+LLM split models)
    // or a standalone ASR model (sensevoice-small, paraformer).
    // The actual routing happens in app::asr::run_asr_cli.
    // Skip the mmproj requirement here; it's enforced by the ASR dispatcher.
    let conflict = if options.embedding {
        Some("--embedding")
    } else if options.dump_logits {
        Some("--dump-logits")
    } else if options.bench {
        Some("--bench")
    } else if options.profile {
        Some("--profile")
    } else {
        None
    };
    if let Some(conflict) = conflict {
        return Err(format!("--audio cannot be used with {conflict}"));
    }
    if options.max_tokens == Some(0) {
        return Err("--audio requires --max-tokens greater than 0".into());
    }
    // One speculative draft axis at a time: the runtime implements the MTP
    // head, the DSpark sidecar, and the n-gram lookup as exclusive decode
    // paths, so stacked flags would leave one silently dead. A n-gram
    // budget below the lookup size is rejected the same way — llama.cpp's
    // ngram-simple never drafts there.
    if options.effective_ngram_draft() > 0 {
        if options.effective_mtp_draft() > 0 || options.dspark_model.is_some() {
            return Err(
                "--ngram-draft cannot be combined with --mtp-draft or --dspark-model".into(),
            );
        }
        if options.effective_ngram_draft() < options.effective_ngram_lookup() {
            return Err(format!(
                "--ngram-draft {} is below the lookup size {}: ngram-simple drafts \
                 nothing when the draft length is under the lookup size",
                options.effective_ngram_draft(),
                options.effective_ngram_lookup()
            ));
        }
    }
    Ok(())
}

pub fn resolve_cli_generation_options(options: &CliOptions) -> (usize, f32) {
    (
        options
            .max_tokens
            .unwrap_or(if options.audio.is_some() { 256 } else { 128 }),
        options
            .temperature
            .unwrap_or(if options.audio.is_some() { 0.0 } else { 0.6 }),
    )
}

pub fn transcription_options(
    options: &CliOptions,
) -> crate::models::qwen3::asr::model::TranscriptionOptions {
    let language = options
        .language
        .as_ref()
        .filter(|language| !language.eq_ignore_ascii_case("auto"))
        .cloned();
    crate::models::qwen3::asr::model::TranscriptionOptions {
        language,
        prompt: options.prompt.clone(),
        max_new_tokens: resolve_cli_generation_options(options).0,
    }
}

/// Whether the model file is a Qwen-Image-2.1 DiT.
///
/// The size and guidance flags are shared with Mage-Flow, so the validator
/// has to look at the model to decide whether they are allowed. The model
/// is memory mapped, so this costs a header read.
fn is_qwen_image_2_1_model(model: &std::path::Path) -> bool {
    use crate::format::ggufrs::ComponentRole;
    let Ok(source) = crate::format::ggufrs::open_model_source(model, ComponentRole::Llm) else {
        return false;
    };
    crate::models::diffusion::qwen_image_2_1::matches_signature(source.as_ref())
}

#[cfg(test)]
mod underdog_woof_tests {
    use super::*;

    #[test]
    fn bundled_woof_skips_the_projector_and_rejects_other_tasks() {
        let fixture = crate::app::tts::tests::WoofMetadataFixture::new();
        let mut options = CliOptions {
            model: fixture.0.clone(),
            tts: true,
            prompt: Some("Hi.".into()),
            out: Some("speech.wav".into()),
            ..Default::default()
        };
        assert!(validate_cli_options(&options).is_ok());
        options.tts = false;
        options.embedding = true;
        assert!(validate_cli_options(&options)
            .unwrap_err()
            .contains("requires --tts"));
    }
}
