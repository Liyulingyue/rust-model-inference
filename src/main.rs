use std::path::Path;
use std::sync::Arc;

use rust_model_inference::app;
use rust_model_inference::format::ggufrs::ComponentRole;
use rust_model_inference::models::diffusion::ming_image;
use rust_model_inference::models::diffusion::qwen_image_2_1::matches_signature;
use rust_model_inference::models::embeddinggemma2::{self, TextGgufFlavor};
use rust_model_inference::models::qwen3::asr::model::open_bundled_audio_source;
use rust_model_inference::models::qwen3::embedding::print_embedding;
use rust_model_inference::models::{motubrain2, unlimited_svg};
use rust_model_inference::open_model_source;
use rust_model_inference::ops;
use rust_model_inference::ops::generation_runtime::RankedSampling;
use rust_model_inference::DreamXConfig;
use rust_model_inference::MetaValue;
use rust_model_inference::TensorSource;

const USAGE: &str = "Usage: rust-model-inference --model <path.gguf-or-ggufrs> [--prompt ...] [--threads N] [--compute cpu|auto|vulkan (default cpu); --gpu aliases auto] [--kv-cache f16|f32] [--prefill-batch-size N (default 64)] [--max-context N (default 8192)] [--repetition-penalty α (default 1.0 = disabled)] [--serve [--host 0.0.0.0] [--port 8080]]\n\nFLUNG-8B: --model <safetensors-directory|flung.gguf> --prompt TEXT [--steps N --stable-stop N --max-tokens N --threads N --compute cpu|auto|vulkan] | Semi-autoregressive flow language model; official BF16 safetensors or the BF16/Q4_0 GGUF this repository exports; a Q4_0 GGUF on a Vulkan device runs the persistent device graph (all 34 layers in one command buffer); see docs/develop/FLUNG.md

Streaming translation: --model <Confucius4-T3PO.gguf> --translate zh2en|en2zh [--latency-mode low|native|high] [--prompt TEXT] [--max-tokens N]. Without --prompt, feed one text chunk per line on stdin. EOF flushes pending input. HTTP POST /v1/translations.

Text generation accepts --seed N (nonnegative), --top-k N and --top-p P only when supported by the decoder. Omit --seed for the original sampling behavior. Use --temp 0 for greedy decoding.
MTP draft head: --mtp-draft N turns the Qwen3.5 decode into a speculative one: the checkpoint's own MTP head (block 64) proposes N tokens per round and the target verifies them in one forward pass. Greedy only (--temp 0) and text-only prompts; the draft head runs on the CPU, so on a 27B Q8_0 checkpoint the speculative decode is not faster than the plain one (the forward is compute bound). Qwen4 checkpoints that carry an MTP head are supported too, on --compute cpu or auto. See docs/develop/TODO.md (TODO-072).
Chat template: --jinja renders the GGUF's own `tokenizer.chat_template` (a Jinja2 program) with minijinja instead of the built-in per-architecture builder; --chat-template-file <path.jinja> overrides it and implies --jinja. --chat-template <name> still selects a built-in preset (chatml/llama3/gemma/lfm2/glm4/exaone/phi/none). Dory chat uses the checkpoint template by default, including its thinking default. Use --no-thinking for direct answers. tests/jinja_chat_template_ab.rs compares the two paths on real GGUFs: Qwen3 is asserted to match token for token, and LFM2.5 records a known divergence where the template is the correct one.\n\nLongCat Image Edit: --kind edit|turbo --model <transformer.gguf> --components <dir> --input <image.png> --instruction TEXT --out edited.png [--side 1024] [--steps N] [--guidance F32] [--seed N]; <dir> holds text_encoder/, vae/ and tokenizer/ safetensors, shared by both kinds; the two kinds use different Flux schedules so the step/guidance defaults differ (Edit 50/4.5, Turbo 8/1.0)\n\nQwen-Image-2.1 / Turbo: add --qwen-image-turbo for the Turbo checkpoint (fixed 8-step schedule, CFG 1); --model <qwen-image-2.1-Q8_0.gguf> --text-encoder <Qwen3-VL-8B.gguf> --vae <Qwen-Image-2.1/vae/diffusion_pytorch_model.safetensors> --prompt TEXT --out image.png [--width N --height N --steps N --cfg N --seed N] [--image reference.png --mmproj vision.gguf --reference another.png]\nAstronex-World: --astronex --model <Astronex-World-BF16.gguf> --mmproj <mmproj-Astronex-World.gguf> --prompt TEXT --out video.mp4 [--width N --height N --video-frames N --fps N --steps 8 --cfg-scale N --seed N] [--image first-frame.png] | T2V or first-frame I2V; causal 8-frame blocks, 20-frame KV window, 8-step Flow-UniPC; add --gpu with the Vulkan build; writing the video needs ffmpeg on PATH\n\nUnlimited-OCR-2: --model <official-safetensors-directory-or-native.gguf> --image first.png [--reference next.png ...] [--prompt TEXT] [--max-tokens N] [--max-context N] [--out result.txt --overwrite] | 1024px base, greedy OCR; --compute auto / --gpu hybrid offload; --compute vulkan requires a usable device and moves the linear projections only; CLI/HTTP OCR; see tools/oracle/unlimited_ocr/README.md\n\nMage-Flow: --model <dit.gguf> --text-encoder <text.gguf> --vae <vae.gguf> --prompt TEXT --out image.png [--resolution N | --width N --height N] [--steps N --cfg N --seed N --noise fixed.f32] [--image reference.png --mmproj vision.gguf --reference another.png]\n\nSenseNova-U1.6-8B-MoT: --model <dir>/SenseNova-U1.6-8B-MoT-Q8_0.gguf --prompt TEXT --out image.png [--width N --height N (multiples of 32) --steps N --cfg F32 --seed N] | single unified GGUF (Qwen3-8B dual-branch trunk + two vision embedding towers + pixel-space ConvDecoder head, no VAE); the tokenizer files (vocab.json/merges.txt) are read from the directory holding --model; --compute auto / --gpu with the Vulkan build offloads the linear projections to the device (attention/conv/decoder stay on the host); text-to-image only (no --image/--reference, no think mode)\n\nRerank mode: --rerank --rerank-query <TEXT> [--rerank-doc <TEXT> ...] | [--rerank-documents <FILE>] [--rerank-instruction <TEXT>] [--rerank-max-tokens N] | cross-encoder scoring; backend picked by GGUF arch (jina-bert-v2 + cls.weight/cls.bias → bert forward, qwen3 + cls.output.weight + pooling_type=4 → qwen3 trunk + 2-class head); one sigmoid'd score per document in [0, 1]\n\nJEV mode: --jev --jev-context <text> --jev-question <text> --jev-option <a> [--jev-option <b> ...] | single-forward-pass decision scoring over candidate labels A/B/C/…\n\nJEV grouped: --jev --jev-multi [--jev-option <pos> --jev-option <neg> ...] (pairs) or --jev-block <label> --jev-option <a> [--jev-option <b> ...] (blocks)\n\nServer mode: --serve [--host 0.0.0.0] [--port 8080] --model <path> [--mmproj ...] [--tts] [--embedding] | Image generation (P-JiT, Z-Image, ERNIE-Image): --serve --model <dit.gguf> --text-encoder <text.gguf> --vae <vae.gguf> serves POST /v1/images/generations; the model is recognized by its weights, and the prompt comes with the request\n\nCLM mode: --jev --clm-head <clm-heads.gguf> --jev-context <text> --jev-question <text> --jev-option <a> [--jev-option <b> ...] | cosine scoring via CLM projection heads on the chosen encoder (state = context, blank line, question; candidates verbatim\n\nGLiNER2 mode: --jev --gliner2-decide --model <gliner2-decide.gguf> --jev-context <text> [--gliner2-schema <json> | --jev-question <name> --jev-option <a> [--jev-option <b> ...]] | one DeBERTa-v3 pass scores every label of every task; --gliner2-schema takes a classify_text-shaped mapping: {intent: [a, b], aspects: {labels: [x], multi_label: true, cls_threshold: 0.4}}

Wall-Brain-9B-0930 uses --mmproj <vision.gguf> with repeated --image <path> or one --video <path>.\n
Sophon Thinker audio input uses --audio-mmproj <audio-projector.gguf>.\n\n
Fish Audio Drama 3: --tts --model <drama-3 directory> --prompt TEXT --out speech.wav [--max-tokens FRAMES] [--temp 0] [--seed 42] [--top-k K] [--top-p P] [--ref-audio authorized.wav --ref-text TRANSCRIPT] [--compute cpu|auto|vulkan] [--overwrite] | 44.1 kHz mono, Vulkan covers DAC only, requires converted codec.safetensors or codec.gguf. See tools/oracle/drama3/README.md

ACE-Music-V1-Flash song mode: --song --model <ace.gguf> --caption TEXT [--lyrics TEXT] --out song.wav [--duration SECONDS] [--bpm N] [--keyscale S] [--timesignature S] [--language CODE] [--seed N] [--steps N] [--sampler euler|ab3|midpoint] [--no-streaming] [--song-drafter] [--threads N] | 48 kHz stereo music: the language model writes the plan and the music tokens, the diffusion transformer turns them into latents and the spectrogram decoder renders them; the song is rendered window by window (the upstream's streaming recipe) unless --no-streaming asks for one pass over the whole song; the decoder's convolutions run in the plane-wise form, so a song renders in seconds on the CPU; --song-drafter decodes the music stage with the package's DSpark draft (off by default: on the CPU the speculation is slower than the plain decoding); HTTP POST /v1/audio/song takes the same fields; see tools/oracle/ace_music/README.md

PiVo-1.4M: --tts --model pivo-F32.gguf --prompt TEXT --out speech.wav [--voice Pi|Vo] [--speed 0.5..2] [--pronunciations JSON] | English, 16 kHz mono; bundled vocoder, no --mmproj; CPU/Auto; HTTP /v1/audio/speech; see tools/oracle/pivo/README.md

Underdog-Woof: --tts --model woof-f32.gguf --prompt TEXT --out speech.wav [--voice juno|mira] [--seed U32] [--temperature 0.5] | English, 24 kHz mono; bundled decoder, no --mmproj; HTTP /v1/audio/speech accepts voice, seed, temperature, normalize and response_format wav|pcm

VoxCPM2 --tts --model VoxCPM2-BF16.gguf (--prompt TEXT | --input FILE|-) --out speech.wav [--instruction STYLE] [--reference WAV] [--ref-audio WAV --ref-text TEXT] [--seed U32] [--steps N] [--cfg-scale F] [--max-tokens PATCHES] | 48 kHz mono, HTTP /v1/audio/speech supports streaming PCM

AuK TTS mode: --model auk-base-f16.gguf --vae auk-vae-f32.gguf [--text-encoder qwen2.5-omni-3b-q8_0.gguf] --prompt \"<TEXT>\" --out speech.wav [--steps N (default 32)] [--resolution SR (default 24000)] [--duration-seconds N (default 1)] [--cfg-scale α (default 2.0)] [--auk-sway α (default -1.0, sway-warped time grid)] [--auk-flash (pin the AuK-Flash recipe: 4 steps, cfg 0, official time grid)] [--instruction \"<voice/style>\" (instruct TTS)] [--ref-audio ref.wav (CFMEdit reference voice with audio tower)] | 24 kHz mono speech generation";
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DispatchMode {
    Astronex,
    DreamX,
    QwenDrive,
    Yue2,
    Song,
    Tts,
    Laya,
    Timestral,
    Model,
}

fn dispatch_mode(options: &app::CliOptions) -> DispatchMode {
    if options.timestral_request.is_some() {
        DispatchMode::Timestral
    } else if options.astronex {
        DispatchMode::Astronex
    } else if options.dreamx {
        DispatchMode::DreamX
    } else if options.planner.is_some() || options.perception.is_some() {
        DispatchMode::QwenDrive
    } else if options.yue2 {
        DispatchMode::Yue2
    } else if options.song {
        DispatchMode::Song
    } else if options.tts && options.edgeinstant_voice.is_none() && options.tts_model.is_none() {
        DispatchMode::Tts
    } else if options.laya_request.is_some() {
        DispatchMode::Laya
    } else {
        DispatchMode::Model
    }
}

/// Only defer validation for text generation. Other tasks keep their own
/// sampling contracts, including signed diffusion seeds and speech seeds.
fn sampling_before_dispatch(
    options: &app::CliOptions,
    arch: Option<&str>,
) -> Option<RankedSampling> {
    if dispatch_mode(options) != DispatchMode::Model
        || options.serve
        || options.jev
        || options.tts
        || options.duplex
        || options.embedding
        || options.rerank
        || arch.is_none()
    {
        return Some(RankedSampling::NONE);
    }
    if arch == Some(rust_model_inference::models::edgeinstant::ARCH) {
        return Some(rust_model_inference::models::edgeinstant::RANKED_SAMPLING);
    }
    if options.text_encoder.is_some()
        || options.vae.is_some()
        || options.audio.is_some()
        || options.audio_mmproj.is_some()
        || options.video.is_some()
        || options.tts_model.is_some()
    {
        return Some(RankedSampling::NONE);
    }
    None
}

/// Architectures whose **text** path serves a bare `--mmproj`.
///
/// A projector with no image has no vision tower to run: the Qwen3-VL
/// multimodal path requires media, and without media the request belongs to
/// the text path. `qwen3vl` has been routed that way since TODO-056;
/// `qwen2vl` joins it after its text path was verified on real weights
/// (TODO-048).
///
/// `qwen3vlmoe` is deliberately absent: its MoE text path has never been
/// verified, and routing it there would turn a clear error into a silent
/// wrong answer (TODO-048).
///
/// `has_prompt` keeps the interactive entry out of it. Without a prompt the
/// REPL has no image to expand, so the projector still has to be reported
/// (TODO-056) rather than dropped. `qwen3vl` is the exception: its own
/// decoder validator already rejects the interactive entry with a message
/// that names the architecture.
fn mmproj_without_media_uses_text_path(arch: &str, has_prompt: bool) -> bool {
    match arch {
        "qwen3vl" => true,
        "qwen2vl" => has_prompt,
        _ => false,
    }
}

/// `--mmproj` without a prompt or media is the interactive entry, but the
/// REPL only reads text lines: it has no way to attach an image per turn.
/// Before this check the generic multimodal branch caught the bare
/// projector, ran one empty-prompt generation and exited, silently dropping
/// both the REPL and the projector (TODO-056).  There is no sensible silent
/// choice between "text-only REPL" and "one empty multimodal turn", so fail
/// loudly and let the user pick.
fn validate_interactive_mmproj(
    arch: &str,
    prompt: &str,
    has_media: bool,
    has_mmproj: bool,
) -> Result<(), String> {
    // qwen3vl already rejects interactive mode in its own decoder validator,
    // with a message that names the architecture rather than the projector.
    if !has_mmproj
        || !prompt.is_empty()
        || has_media
        || mmproj_without_media_uses_text_path(arch, false)
    {
        return Ok(());
    }
    Err(
        "--mmproj requires --prompt or media input; the interactive REPL has no \
         image input, so the projector would be ignored (omit --mmproj for text chat)"
            .into(),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioRoute {
    Asr,
    Gemma4,
    Multimodal,
}

fn dispatch_audio_arch(arch: &str, audio_only_qwen3a: bool) -> Result<AudioRoute, String> {
    match arch {
        // qwen3 covers Fun-ASR-Nano (qwen3-0.6b LLM + funasr encoder mmproj);
        // qwen3vl covers Qwen3-Audio ASR; qwen2 covers VibeVoice ASR;
        // sensevoice-small and paraformer are standalone ASR models.
        "qwen3"
        | "qwen3vl"
        | "qwen2"
        | "sensevoice-small"
        | "paraformer"
        | "audio8_asr_infinite"
        | "cohere_asr_v2"
        | "funasr_nano"
        | "hy_v3" => Ok(AudioRoute::Asr),
        // A qwen3vlmoe decoder with an audio-only qwen3a mmproj is
        // Search-ASR. A full Qwen3-Omni mmproj also carries the vision tower,
        // so it is not forced into the ASR entry; its own multimodal path
        // decides which media it accepts.
        "qwen3vlmoe" if audio_only_qwen3a => Ok(AudioRoute::Asr),
        "qwen3vlmoe" => Ok(AudioRoute::Multimodal),
        "qwen2vl" => Ok(AudioRoute::Multimodal),
        "gemma4" => Ok(AudioRoute::Gemma4),
        _ => Err(format!(
            "--audio is not supported for architecture {arch:?}"
        )),
    }
}

/// True when the projector is the audio-only Qwen3A tower used by
/// Search-ASR, as opposed to a full Qwen3-Omni mmproj that also has vision.
fn is_audio_only_qwen3a(source: &dyn TensorSource) -> bool {
    matches!(
        source.metadata("clip.has_audio_encoder"),
        Some(MetaValue::Bool(true))
    ) && matches!(
        source.metadata("clip.audio.projector_type"),
        Some(MetaValue::String(value)) if value == "qwen3a"
    ) && !matches!(
        source.metadata("clip.has_vision_encoder"),
        Some(MetaValue::Bool(true))
    )
}

fn qwen3vlmoe_has_audio_only_qwen3a(
    model_path: &Path,
    explicit_mmproj: Option<&Path>,
) -> Result<bool, String> {
    let source: Arc<dyn TensorSource> = match explicit_mmproj {
        Some(path) => Arc::from(
            open_model_source(path, ComponentRole::Mmproj).map_err(|error| error.to_string())?,
        ),
        None => match open_bundled_audio_source(model_path)? {
            Some(source) => source,
            None => return Ok(false),
        },
    };
    Ok(is_audio_only_qwen3a(source.as_ref()))
}

fn validate_audio_route(route: AudioRoute, has_image: bool) -> Result<(), String> {
    if route == AudioRoute::Asr && has_image {
        return Err("ASR --audio cannot be used with --image".into());
    }
    Ok(())
}

fn validate_audio_temperature(route: AudioRoute, temperature: Option<f32>) -> Result<(), String> {
    if route == AudioRoute::Asr && temperature.is_some_and(|value| value != 0.0) {
        return Err("ASR requires greedy decoding; --temp must be 0".into());
    }
    Ok(())
}

// Text generation can enter through either the prompt branch or a supplied projector.
fn validate_speculative_arch(arch: &str, options: &app::CliOptions) -> Result<(), String> {
    if options.effective_mtp_draft() > 0
        && !matches!(
            arch,
            "qwen35" | "qwen35moe" | "qwen4exp" | "edge0" | "sensenova_loop"
        )
    {
        return Err(format!("--mtp-draft needs the hybrid trunk; architecture {arch} has no speculative decode path"));
    }
    if options.dspark_model.is_some() {
        app::text::runtime::validate_dspark_arch(arch)?;
    }
    if options.effective_ngram_draft() > 0 && arch != "qwen35" {
        return Err(format!("--ngram-draft needs the qwen35 trunk target; architecture {arch} has no speculative verify path"));
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}\n\nMing Image Design: --model <checkpoint directory or GGUF> --prompt TEXT --out image.png [--width N --height N | --resolution N] [--image reference.png] [--steps N --cfg V --seed N] [--compute cpu|auto|vulkan]\n\nIdol image-to-3D: --image-to-3d --model <Idol directory|self-contained GGUF> [--components <models root, directory only>] --image object.png --out object.ply [--geometry-mode synthetic|real --num-gaussians 262144 --steps 50 --cfg 3 --seed 42]; --compute cpu|auto|vulkan; --serve exposes /v1/3d/generations\n\nAudio enhancement: --enhance --model <RE-USE or VoxLock directory/model.safetensors> --audio input.wav --out output.wav [--compute cpu|auto|vulkan] [--overwrite] | PCM16 WAV; VoxLock requires 16 kHz mono, supports safetensors F32 and ONNX v2 fp32/fp16/int8/int8-full\n\nWeVisOne-VL: --model text.gguf --mmproj vision.gguf --wevisone-decoder decoder.gguf --wevisone-request request.json [--output result.json]\n\nTimestral-209M: --model <timestral-F32.gguf> --timestral-request <series.json> [--threads N] [--compute cpu|auto|vulkan] | time-series forecasting; JSON context and prediction_length in, 21 quantiles out\n\nSystem One (Vela3): --model <base-directory> --system-one-request <request.json|-> [--adapter <vela3-package>] [--threads N] [--compute cpu] | JSON request from a file or stdin; one JSON response to stdout\n\nTHX-02 decisions: --model <thx02.gguf> --decision-request <request.json|-> [--decision-thinker <thinker.gguf>] [--max-context N] [--compute cpu|auto|vulkan] | joint choice/noul/score JSON decisions; --jev supports text and --image; server exposes /v1/decide and /v1/decide/batch\n\nTessera pixel art: --model <tessera.gguf> --prompt TEXT --out sprite.png [--steps 16] [--cfg 3] [--temperature 1] [--input pixel-options.json] [--seed 0] [--num-samples N] [--preview-dir DIR] [--overwrite] | 16x16 RGBA sprite; a preview is the per-pixel argmax of that step, while the final PNG keeps the confidence-committed sampled colors; outputs and previews are not overwritten unless --overwrite is given; F32/F16/BF16 weights match the official reference exactly, quantized weights change some pixels and how much also depends on the host ISA");
        println!("\nPaddleOCR-VL: --model <safetensors directory or GGUF> --image <path|-> [--prompt OCR:] [--max-tokens N] [--out result.txt --overwrite] [--compute cpu|auto|vulkan]. Use the official task prompt for tables, formulas, charts, seals or spotting.");
        println!("\nUnlimited-SVG: --model <safetensors directory or GGUF> --image raster.png [--out result.svg --overwrite] [--max-tokens N] [--compute cpu|auto|vulkan]");
        println!("\nCohere Transcribe 2: --model <cohere-transcribe-2.0-bf16.gguf|cohere-transcribe-2.0-nano-bf16.gguf> --audio speech.wav [--language auto|ar|de|el|en|es|fr|it|ja|ko|nl|pl|pt|vi|zh] [--transcript-mode verbatim|clean] [--max-tokens N] [--threads N] | 16 kHz mono PCM16 WAV; self-contained GGUF, no --mmproj; greedy only; see docs/usage/cohere-transcribe.md");
        println!("\nKreflux-Reward-9B (the Rerank mode summary above describes the legacy Jina/Qwen3 normalization): --model <Kreflux-Reward-9B-*.gguf> --rerank --rerank-query <PROMPT> --rerank-doc <RESPONSE> [--rerank-doc ...] [--rerank-max-tokens N] [--compute cpu|auto|vulkan] | text-only scalar reward scoring; relevance_score is the raw reward logit; --rerank-instruction, --thinking, --mmproj, --embedding, JEV and non-F32 KV are rejected; see docs/usage/kreflux-reward-9b.md");
        println!("\nImage super-resolution: --image-upscale --model <ImageSR directory|GGUF> [--vae <VAE directory>] --image <path|-> --out result.png [--upscale-factor 1|2|4] [--creativity 0..8 | --one-step-t T] [--compute cpu|auto|vulkan]");
        println!("MiniMax-H3 --model <first.gguf> (--prompt <text> [--image <first>] [--reference <last>] | --video-request <file.json|->) --out <video.mp4> [--steps N --video-frames N --allow-short-video --width W --height H --seed N]");
        println!("World/action: --model <Motubrain Base directory|motubrain2.gguf> --world-action-request <file.json|-> [--compute cpu|auto|vulkan]. Add --world-action-components <manifest.json> for native observations with --compute cpu|auto.");
        println!("MiniCPM-o 4.5/5.5 speech: --model <language.gguf> --tts-model <tts.gguf> --tts-mmproj <token2wav-gguf directory> [--audio-mmproj <audio.gguf> [--ref-audio voice.wav]] [--mmproj <vision.gguf>]");
        println!("  5.5 uses token2wav-gguf/causal_hift.gguf and ships no reference.gguf (duplex --ref-audio is language context only, not voice cloning).");
        println!("  Read with --tts --prompt TEXT --out speech.wav, answer with --prompt TEXT [--audio WAV] --out reply.wav, or use --duplex with --audio-mmproj for JSONL.");
        println!("EdgeIn-Omni-2B: --model <edgeinstant.gguf> --prompt TEXT [--mmproj <edgeinstant-mmproj.gguf> --image FILE | --audio WAV | --video FILE] [--compute cpu|auto|vulkan] [--kv-cache f16|f32] [--edgeinstant-voice <voice.gguf> --out answer.wav]. Add --tts to read the prompt. Use --duplex with --mmproj and --edgeinstant-voice for JSONL voice sessions.");
        println!("ABot-World Iris: --model <iris.gguf> --mmproj <components.gguf> --video-request <file.json|-> --out <video.mp4> [--compute cpu|auto|vulkan]");
        println!("Wan2.1 T2V: --model <wan21.gguf> --prompt TEXT --out video.mp4 [--width N --height N --video-frames N --fps N --steps N --cfg N --seed N --negative-prompt TEXT --video-solver unipc|dpm++ --video-shift N] [--compute cpu|auto|vulkan]. See docs/usage/wan21.md.");
        return;
    }
    // \n\nWeVisOne-VL: --model text.gguf --mmproj vision.gguf --wevisone-decoder decoder.gguf --wevisone-request request.json [--output result.json]\n\nTimestral-209M: --model <timestral-F32.gguf> --timestral-request <series.json> [--threads N] [--compute cpu|auto|vulkan] | time-series forecasting; JSON context and prediction_length in, 21 quantiles out\n\nSystem One (Vela3): --model <base-directory> --system-one-request <request.json|-> [--adapter <vela3-package>] [--threads N] [--compute cpu] | JSON request from a file or stdin; one JSON response to stdout\n\nTHX-02 decisions: --model <thx02.gguf> --decision-request <request.json|-> [--decision-thinker <thinker.gguf>] [--max-context N] [--compute cpu|auto|vulkan] | joint choice/noul/score JSON decisions; --jev supports text and --image; server exposes /v1/decide and /v1/decide/batch\n\nGLiNER2 boundary mode: --jev --gliner2-boundary --model <gliner2.5-boundary.gguf> --jev-context <text> --gliner2-schema <json> | span extraction; the schema is {\"entities\":[\"person\",\"location\"],\"entity_descriptions\":{...}} (the dict form {\"entities\":{\"person\":[...]}} is also accepted). Output is (start, end) word spans per field; --jev-output json for machine-readable.\n\nServer mode: --serve delegates to app::server::run_server which has its
    // own --host/--port pre-parser and reuses the shared CLI parser for the rest.
    if args.iter().any(|arg| arg == "--serve")
        && !args.iter().any(|arg| {
            matches!(
                arg.as_str(),
                "--timestral-request" | "--system-one-request" | "--adapter" | "--decision-request"
            )
        })
    {
        app::server::run_server();
        return;
    }
    let options = app::parse_cli_options(&args).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    if options.translate.is_some() {
        let source =
            open_model_source(&options.model, ComponentRole::Llm).unwrap_or_else(|error| {
                eprintln!("{error}");
                std::process::exit(2)
            });
        app::run_or_exit(app::text::run_template_text_cli(
            Arc::from(source),
            &options,
        ));
        return;
    }
    if options.enhance
        && rust_model_inference::models::audio_enhancement::requires_early_dispatch(&options.model)
    {
        app::run_or_exit(app::validate_cli_options(&options));
        app::run_or_exit(options.validate_compute_mode());
        let available = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        app::init_rayon_global_pool(app::resolve_thread_count(options.threads, available));
        app::run_or_exit(app::audio::run_enhancement(&options));
        return;
    }
    if options.transcript_mode.is_some() && options.audio.is_none() {
        eprintln!("--transcript-mode requires --audio");
        std::process::exit(2);
    }
    // Native TTS directories must dispatch before GGUF probing and Vulkan warm-up.
    if options.model.is_dir() && rust_model_inference::models::drama3::is_model(&options.model) {
        app::run_or_exit(app::validate_cli_options(&options));
        let available = std::thread::available_parallelism().map_or(1, |n| n.get());
        app::init_rayon_global_pool(app::resolve_thread_count(options.threads, available));
        app::run_or_exit(app::run_tts_cli(&options));
        return;
    }
    if options.world_action_request.is_some() || motubrain2::matches_directory(&options.model) {
        let available = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        app::run_or_exit(app::world_action::run_cli(
            &options,
            app::resolve_thread_count(options.threads, available),
        ));
        return;
    }
    let mut source = if options.model.is_file() {
        // A video model is selected by its GGUF architecture. Preserve split
        // loader errors before the generic Astronex flag validation runs.
        if options.astronex_frames.is_some() && !options.astronex {
            Some(open_or_exit(&options.model, ComponentRole::Llm))
        } else {
            open_model_source(&options.model, ComponentRole::Llm).ok()
        }
    } else {
        None
    };
    let ranked_sampling =
        sampling_before_dispatch(&options, source.as_deref().map(app::arch_of).as_deref());
    if options.edgeinstant_voice.is_some()
        && source.as_deref().map(app::arch_of).as_deref()
            != Some(rust_model_inference::models::edgeinstant::ARCH)
    {
        app::run_or_exit(Err(
            "--edgeinstant-voice requires an EdgeInstant Thinker".into()
        ));
        return;
    }
    if source.as_deref().is_some_and(motubrain2::matches_source) {
        app::run_or_exit(app::world_action::validate_flags(&options, false));
        return;
    }
    if options.world_action_components.is_some() {
        eprintln!(
            "--world-action-components requires a Motubrain Base directory or motubrain2 GGUF"
        );
        std::process::exit(2);
    }
    if let Some(kind) = source
        .as_deref()
        .and_then(rust_model_inference::models::diffusion::video_generation::Kind::detect)
    {
        let available = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let threads = app::resolve_thread_count(options.threads, available);
        app::init_rayon_global_pool(threads);
        app::run_or_exit(app::video_generation::run_cli(
            kind,
            Arc::from(source.expect("text-to-video model was just detected")),
            &options,
            threads,
        ));
        return;
    }
    if options.video_solver.is_some() || options.video_shift.is_some() {
        app::run_or_exit(Err(
            "--video-solver and --video-shift require a supported text-to-video model".into(),
        ));
    }
    if rust_model_inference::models::paddleocr_vl::matches_directory(&options.model)
        || source
            .as_deref()
            .is_some_and(rust_model_inference::models::paddleocr_vl::matches_source)
    {
        app::run_or_exit(app::element_recognition::run_cli(&options, source));
        return;
    }
    if let Some(result) = app::try_run_voxcpm2_cli(&options, &mut source) {
        app::run_or_exit(result);
        return;
    }
    if options.image_upscale {
        app::run_or_exit(app::image_upscale::run_cli(&options));
        return;
    }
    if options.model.is_dir() && rust_model_inference::models::flung::matches_dir(&options.model) {
        let available = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let threads = app::resolve_thread_count(options.threads, available);
        app::init_rayon_global_pool(threads);
        app::run_or_exit(app::flung::run_cli(&options, threads));
        return;
    }
    if source
        .as_deref()
        .is_some_and(rust_model_inference::models::flung::matches_source)
    {
        let available = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let threads = app::resolve_thread_count(options.threads, available);
        app::init_rayon_global_pool(threads);
        let source = source.expect("FLUNG source was just checked");
        app::run_or_exit(app::flung::run_cli_source(&options, threads, source));
        return;
    }
    if options.preview_dir.is_some()
        && !source
            .as_deref()
            .is_some_and(rust_model_inference::models::tessera::matches)
    {
        eprintln!("--preview-dir requires a Tessera image model");
        std::process::exit(2);
    }
    if ming_image::is_checkpoint_directory(&options.model)
        || source.as_deref().is_some_and(ming_image::is_arch)
    {
        let available = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        app::run_or_exit(app::run_ming_image_cli(
            &options,
            source,
            app::resolve_thread_count(options.threads, available),
        ));
        return;
    }
    if source
        .as_deref()
        .is_some_and(|source| app::text::is_template_text_arch(app::text::text_arch(source)))
    {
        let source = Arc::from(source.expect("text source was just checked"));
        app::run_or_exit(app::text::run_template_text_cli(source, &options));
        return;
    }
    if source.as_deref().is_some_and(unlimited_svg::matches_source)
        || (options.model.is_dir() && unlimited_svg::matches_model(&options.model))
    {
        drop(source);
        app::run_or_exit(app::image_vectorization::run_cli(&options));
        return;
    }
    if options.enhance {
        app::run_or_exit(app::validate_cli_options(&options));
        app::run_or_exit(options.validate_compute_mode());
        let available = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        app::init_rayon_global_pool(app::resolve_thread_count(options.threads, available));
        app::run_or_exit(app::audio::run_enhancement(&options));
        return;
    }
    // Reject mixed JSON/task modes before any early media route can run.
    if options.timestral_request.is_some()
        || options.system_one_request.is_some()
        || options.adapter.is_some()
        || app::geometry::selected(&options)
        || options.decision_request.is_some()
        || options.decision_thinker.is_some()
    {
        app::run_or_exit(app::validate_cli_options(&options));
    }
    app::run_or_exit(options.validate_compute_mode());
    let _compute_scope = options
        .compute_policy()
        .configure_cli()
        .unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(2);
        });
    // Resolved thread count for both LLM ComputePool and rayon global pool.
    let available_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let n_threads = app::resolve_thread_count(options.threads, available_threads);
    if source
        .as_deref()
        .is_some_and(rust_model_inference::models::diffusion::minimax_h3::matches_model)
    {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::audio_video::run_cli(
            Arc::from(source.expect("checked video source")),
            &options,
            n_threads,
        ));
        return;
    }
    if options.video_request.is_some() {
        let source = source.unwrap_or_else(|| open_or_exit(&options.model, ComponentRole::Llm));
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::iris_video::run_iris_cli(
            Arc::from(source),
            &options,
            n_threads,
        ));
        return;
    }
    if app::geometry::selected(&options) {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::geometry::run_cli(&options));
        return;
    }
    if let Some(source) = source {
        if rust_model_inference::models::diffusion::abot_world_iris::matches_model(source.as_ref())
        {
            app::run_or_exit(Err(
                "Iris requires --video-request <file.json|-> and --out <video.mp4>".into(),
            ));
            return;
        }
        if rust_model_inference::models::tessera::matches(source.as_ref()) {
            app::init_rayon_global_pool(n_threads);
            app::run_or_exit(app::run_tessera_cli(Arc::from(source), &options, n_threads));
            return;
        }
    }
    if options.decision_request.is_some() {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::decision::run_cli(&options, n_threads));
        return;
    }
    if options.system_one_request.is_some() {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::system_one::run_cli(&options, n_threads));
        return;
    }
    if options.wevisone_request.is_some() {
        app::run_or_exit(app::validate_cli_options(&options));
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::wevisone_vl::run_cli(&options, n_threads));
        return;
    }
    if rust_model_inference::models::ocria::matches_model(&options.model) {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::ocr_nano::run_cli(&options, n_threads));
        return;
    }
    if options.ocr_layout.is_some() {
        app::run_or_exit(Err(
            "--ocr-layout requires an OCRia model (--model <ocria.gguf>)".into(),
        ));
    }
    if options.ocr_options.is_some() {
        app::run_or_exit(Err(
            "--ocr-options requires an OCRia model (--model <ocria.gguf>)".into(),
        ));
    }
    if rust_model_inference::models::unlimited_ocr::matches_model(&options.model) {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(rust_model_inference::models::unlimited_ocr::run_cli(
            &options, n_threads,
        ));
        return;
    }
    if options.jev && rust_model_inference::models::decision::is_model_directory(&options.model) {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::decision::jev::run_jev_cli(None, &options, n_threads));
        return;
    }
    // A native JEV model must validate its flags before another task loads components.
    let early_jev_source: Option<Arc<dyn TensorSource>> = if options.jev {
        open_model_source(&options.model, ComponentRole::Llm)
            .ok()
            .map(Arc::from)
    } else {
        None
    };
    if let Some(source) = early_jev_source.as_ref().filter(|source| {
        rust_model_inference::models::decision::is_arch(&app::arch_of(source.as_ref()))
    }) {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::decision::jev::run_jev_cli(
            Some(source.clone()),
            &options,
            n_threads,
        ));
        return;
    }
    // LongCat Image Edit. Selected purely by its own flags rather than by GGUF
    // architecture, because the transformer advertises generic `flux` metadata
    // and would otherwise be claimed by the Z-Image branch below. Runs before
    // the Z-Image option parsing so that validation never sees these flags.
    match app::longcat_cli_options(&options).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    }) {
        Some(longcat_options) => {
            app::init_rayon_global_pool(n_threads);
            app::run_or_exit(app::run_longcat_image_edit(&longcat_options, n_threads));
            return;
        }
        None => {}
    }

    // Astronex-World owns its Wan denoiser/text/VAE pair and must dispatch
    // before the generic diffusion validators can classify it as Z-Image.
    let astronex_options = app::astronex_cli_options(&options).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    if let Some(astronex) = astronex_options {
        if options.gpu {
            ops::enable_gpu();
        }
        app::init_rayon_global_pool(n_threads);
        let main: Arc<dyn TensorSource> =
            Arc::from(app::open_or_exit(&astronex.model, ComponentRole::Llm));
        let components: Arc<dyn TensorSource> =
            Arc::from(app::open_or_exit(&astronex.mmproj, ComponentRole::Mmproj));
        app::run_or_exit(app::run_astronex_cli(
            main, components, &astronex, n_threads,
        ));
        return;
    }

    // Select Mage before Z-Image's shared-component validation rejects edit inputs.
    let early_source: Option<Arc<dyn TensorSource>> = early_jev_source.or_else(|| {
        if dispatch_mode(&options) == DispatchMode::Model
            && !options.model.as_os_str().is_empty()
            && (options.qwen_image_turbo
                || options.text_encoder.is_some()
                || options.vae.is_some()
                || options.out.is_some()
                || options.width.is_some()
                || options.height.is_some()
                || options.cfg.is_some()
                || options.noise.is_some()
                || !options.references.is_empty())
        {
            Some(Arc::from(open_or_exit(&options.model, ComponentRole::Llm)))
        } else {
            None
        }
    });
    if options.qwen_image_turbo
        && early_source
            .as_ref()
            .is_none_or(|s| !matches_signature(s.as_ref()))
    {
        eprintln!("--qwen-image-turbo requires a Qwen-Image-2.1 DiT GGUF");
        std::process::exit(2);
    }
    if let Some(source) = early_source.as_ref().filter(|s| {
        s.metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            == Some("pjit")
    }) {
        app::run_or_exit(app::run_pjit_cli(source.clone(), &options, n_threads));
        return;
    }
    if let Some(source) = early_source.as_ref().filter(|s| {
        s.metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            == Some("flux3")
    }) {
        app::run_or_exit(app::run_flux3_cli(source.clone(), &options, n_threads));
        return;
    }
    if let Some(source) = early_source.as_ref().filter(|s| {
        s.metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            == Some("mage_flow")
    }) {
        app::run_or_exit(app::run_mage_flow_cli(source.clone(), &options, n_threads));
        return;
    }
    // SenseNova-U1.6 is a single unified GGUF image generator. Dispatch it here,
    // before the generic validators, because those reserve `--width` /
    // `--height` / `--cfg` for Mage-Flow (`cli/validate.rs`) and
    // `--components` for LongCat (`cli/options.rs`). The runner below does its
    // own thorough flag validation, so nothing is silently accepted.
    if let Some(source) = early_source.as_ref().filter(|s| {
        s.metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            == Some(rust_model_inference::models::diffusion::sensenova_u1::ARCH)
    }) {
        app::run_or_exit(app::run_sensenova_u1_cli(
            source.clone(),
            &options,
            n_threads,
        ));
        return;
    }
    if let Some(source) = early_source
        .as_ref()
        .filter(|s| matches_signature(s.as_ref()))
    {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::run_qwen_image_2_1_cli(
            source.clone(),
            &options,
            n_threads,
        ));
        return;
    }
    // Drop `text_encoder.is_none()` from the filter so AuK can be detected
    // when --text-encoder is also provided (Qwen2.5-Omni for CFMEdit
    // reference-audio conditioning). The diff-model validators skip path
    // below this is gated on `early_auk_arch.is_none()`, so we still need a
    // positive AuK signal before bypassing them.
    let early_auk_arch = early_source.clone().filter(|s| {
        options.vae.is_some()
            && options.out.is_some()
            && (s
                .metadata("general.architecture")
                .and_then(MetaValue::to_string_val)
                == Some("audiocpp")
                || s.tensor_info("transformer.transformer_blocks.0.attn_norm_x.linear.weight")
                    .is_some())
    });
    // If we already identified the model as AuK, skip the diff-model validators
    // (z_image_cli_options, dreamx_cli_options, yue2_cli_options) that would
    // otherwise error out on missing --text-encoder / --dreamx / --yue2.
    if early_auk_arch.is_none() {
        app::validate_cli_options_with_sampling(&options, ranked_sampling).unwrap_or_else(
            |error| {
                eprintln!("{error}");
                std::process::exit(2);
            },
        );
    }
    let prefill_batch_size = options
        .effective_prefill_batch_size()
        .unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(2);
        });
    let dreamx_options = if early_auk_arch.is_some() {
        None
    } else {
        app::dreamx_cli_options(&options).unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(2);
        })
    };
    let yue2_options = if early_auk_arch.is_some() {
        None
    } else {
        app::yue2_cli_options(&options).unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(2);
        })
    };
    let ace_music_options = if early_auk_arch.is_some() {
        None
    } else {
        app::ace_music_cli_options(&options).unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(2);
        })
    };
    let z_image_options = if yue2_options.is_none() && early_auk_arch.is_none() {
        app::z_image_cli_options_with_sampling(&options, ranked_sampling).unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(2);
        })
    } else {
        None
    };
    let qwen_drive_options = app::qwen_drive_cli_options(&options).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    app::init_rayon_global_pool(n_threads);

    if options.model.as_os_str().is_empty() {
        app::run_self_test();
        return;
    }

    match dispatch_mode(&options) {
        DispatchMode::Timestral => {
            let run = || -> Result<(), String> {
                use rust_model_inference::models::timestral::{ForecastRequest, TimestralModel};
                let path = options
                    .timestral_request
                    .as_ref()
                    .expect("validated Timestral request");
                let request: ForecastRequest = serde_json::from_slice(
                    &std::fs::read(path).map_err(|e| format!("Timestral request: {e}"))?,
                )
                .map_err(|e| format!("Timestral request JSON: {e}"))?;
                let source = open_model_source(&options.model, ComponentRole::Llm)
                    .map_err(|e| e.to_string())?;
                let model = TimestralModel::from_source_with_compute(
                    source.as_ref(),
                    options.compute_policy(),
                )?;
                let result = model.forecast(&request)?;
                println!(
                    "{}",
                    serde_json::to_string(&result).map_err(|e| e.to_string())?
                );
                Ok(())
            };
            app::run_or_exit(run());
            return;
        }
        DispatchMode::Astronex => unreachable!("Astronex is dispatched before shared model setup"),
        DispatchMode::DreamX => {
            let dreamx = dreamx_options.expect("validated DreamX options");
            let main: Arc<dyn TensorSource> =
                Arc::from(open_or_exit(&dreamx.model, ComponentRole::Llm));
            let mmproj: Arc<dyn TensorSource> =
                Arc::from(open_or_exit(&dreamx.mmproj, ComponentRole::Mmproj));
            app::run_or_exit(
                DreamXConfig::from_sources(main.as_ref(), mmproj.as_ref()).map(|_| ()),
            );
            app::run_or_exit(app::run_dreamx_cli(main, mmproj, dreamx, n_threads));
            return;
        }
        DispatchMode::Yue2 => {
            app::run_or_exit(app::run_yue2_cli(
                yue2_options.expect("validated YuE2 options"),
                n_threads,
            ));
            return;
        }
        DispatchMode::Song => {
            app::run_or_exit(app::run_ace_music_cli(
                ace_music_options.expect("validated ACE-Music options"),
                n_threads,
            ));
            return;
        }
        DispatchMode::Tts => {
            app::run_or_exit(app::run_tts_cli(&options));
            return;
        }
        DispatchMode::Laya => {
            let source: Arc<dyn TensorSource> =
                Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
            let model = rust_model_inference::models::laya::LayaModel::from_source(source.as_ref())
                .unwrap_or_else(|error| {
                    eprintln!("Laya load error: {error}");
                    std::process::exit(1);
                });
            let request_path = options
                .laya_request
                .as_ref()
                .expect("validated Laya request");
            let request: rust_model_inference::models::laya::request::Request =
                serde_json::from_slice(&std::fs::read(request_path).unwrap_or_else(|error| {
                    eprintln!("Laya request read error: {error}");
                    std::process::exit(1);
                }))
                .unwrap_or_else(|error| {
                    eprintln!("Laya request JSON error: {error}");
                    std::process::exit(1);
                });
            let result = model.predict(&request).unwrap_or_else(|error| {
                eprintln!("Laya inference error: {error}");
                std::process::exit(1);
            });
            println!("{}", serde_json::to_string_pretty(&result).unwrap());
            return;
        }
        DispatchMode::QwenDrive => {
            app::run_or_exit(app::run_qwen_drive_cli(
                qwen_drive_options.expect("validated Qwen-Drive options"),
                n_threads,
            ));
            return;
        }
        DispatchMode::Model => {}
    }

    // AuK dispatch (MUST run before the ERNIE / Z-Image branches below, since
    // --vae + --out + --model without --text-encoder otherwise errors out as a
    // malformed Z-Image invocation; we probed the arch earlier).
    if let Some(arch_probe) = early_auk_arch {
        let vae: Arc<dyn TensorSource> = Arc::from(open_or_exit(
            options.vae.as_deref().expect("AuK VAE required"),
            ComponentRole::Llm,
        ));
        let text = match options.text_encoder.as_deref() {
            Some(path) => Some(Arc::<dyn TensorSource>::from(open_or_exit(
                path,
                ComponentRole::Llm,
            ))),
            None => None,
        };
        let audio_tower = match options.qwen_omni_bf16.as_deref() {
            Some(path) => Some(Arc::<dyn TensorSource>::from(open_or_exit(
                path,
                ComponentRole::Llm,
            ))),
            None => None,
        };
        app::run_or_exit(app::run_auk_cli(
            arch_probe,
            vae,
            text.clone(),
            options.prompt.as_deref().unwrap_or(""),
            options.steps.unwrap_or(32),
            options.resolution.unwrap_or(24000),
            options.seed.unwrap_or(0),
            options.out.clone().expect("AuK --out required"),
            n_threads,
            options.ref_audio.as_deref(),
            options.instruction.as_deref(),
            options.duration_seconds,
            options.cfg_scale,
            options.auk_sway,
            options.auk_flash,
            audio_tower,
        ));
        return;
    }

    // AuK / audiocpp dispatch: --model (DiT) + --vae + optional --text-encoder
    // for Qwen2.5-Omni conditioning + --text for the prompt.
    if !options.model.as_os_str().is_empty() && options.vae.is_some() && options.out.is_some() {
        let arch_probe: Arc<dyn TensorSource> = early_source
            .clone()
            .unwrap_or_else(|| Arc::from(open_or_exit(&options.model, ComponentRole::Llm)));
        let is_auk = arch_probe
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            .map(|v| v == "audiocpp")
            .unwrap_or(false)
            || arch_probe
                .tensor_info("transformer.transformer_blocks.0.attn_norm_x.linear.weight")
                .is_some();
        if is_auk {
            let vae: Arc<dyn TensorSource> = Arc::from(open_or_exit(
                options.vae.as_deref().expect("AuK VAE required"),
                ComponentRole::Llm,
            ));
            let text = match options.text_encoder.as_deref() {
                Some(path) => Some(Arc::<dyn TensorSource>::from(open_or_exit(
                    path,
                    ComponentRole::Llm,
                ))),
                None => None,
            };
            let audio_tower = match options.qwen_omni_bf16.as_deref() {
                Some(path) => Some(Arc::<dyn TensorSource>::from(open_or_exit(
                    path,
                    ComponentRole::Llm,
                ))),
                None => None,
            };
            app::run_or_exit(app::run_auk_cli(
                arch_probe,
                vae,
                text.clone(),
                options.prompt.as_deref().unwrap_or(""),
                options.steps.unwrap_or(32),
                options.resolution.unwrap_or(24000),
                options.seed.unwrap_or(0),
                options.out.clone().expect("AuK --out required"),
                n_threads,
                options.ref_audio.as_deref(),
                options.instruction.as_deref(),
                options.duration_seconds,
                options.cfg_scale,
                options.auk_sway,
                options.auk_flash,
                audio_tower,
            ));
            return;
        }
    }
    // The AuK-only knobs must not be silently ignored on a non-AuK model.
    if options.auk_flash || options.auk_sway.is_some() {
        eprintln!("--auk-flash / --auk-sway require an AuK model (--model + --vae)");
        std::process::exit(2);
    }
    // ERNIE-Image / ERNIE-Image-Turbo dispatch (MUST run before the Z-Image
    // branch below, since both share --model/--text-encoder/--vae; the GGUF
    // signature distinguishes them -- the unsloth export mis-tags
    // general.architecture as "wan" so we use tensor-name presence as the
    // primary signal).
    if options.model.as_os_str().is_empty() == false
        && options.text_encoder.is_some()
        && options.vae.is_some()
        && options.out.is_some()
        && options.prompt.is_some()
    {
        let arch_probe: Arc<dyn TensorSource> = early_source
            .clone()
            .unwrap_or_else(|| Arc::from(open_or_exit(&options.model, ComponentRole::Llm)));
        // The published ERNIE export mis-tags `general.architecture` as
        // "wan", so the probe in the model layer looks at the tensor names.
        let is_ernie_image =
            rust_model_inference::models::diffusion::ernie_image::matches_signature(
                arch_probe.as_ref(),
            );
        if is_ernie_image {
            // The backend follows the weight format.
            //
            // The device only has an int8 dot-product kernel for Q8_0. The
            // K-quant family has one scalar kernel and no vectorized
            // variant, because its block-scaled int32 accumulation does not
            // fit the int8 dot product that Q8_0 uses (TODO-032), and a
            // Q4_K_M model measures 17.6x slower on the device than on the
            // CPU there. ERNIE's own Q4_K_M DiT measures 2.2x slower
            // (TODO-073), so it stays on the CPU.
            //
            // A Q8_0 DiT is the other case: every projection then takes the
            // int8 path, which is where the device is at least as fast as
            // the CPU. That is a different model file, not a different
            // mode, so the choice is made from the weights themselves.
            let k_quant = rust_model_inference::models::diffusion::ernie_image::is_k_quant(
                arch_probe.as_ref(),
            );
            let _cpu = k_quant
                .then(|| rust_model_inference::compute::ComputePolicy::Cpu.enter_legacy_scope());
            let turbo = options
                .model
                .to_string_lossy()
                .to_lowercase()
                .contains("turbo");
            if k_quant {
                eprintln!(
                    "compute scope=ernie_image backend=Cpu reason=kquant_weights_slower_on_device"
                );
            }
            let text: Arc<dyn TensorSource> = Arc::from(open_or_exit(
                options
                    .text_encoder
                    .as_deref()
                    .expect("ERNIE-Image text encoder required"),
                ComponentRole::Llm,
            ));
            let vae: Arc<dyn TensorSource> = Arc::from(open_or_exit(
                options.vae.as_deref().expect("ERNIE-Image VAE required"),
                ComponentRole::Llm,
            ));
            app::run_or_exit(app::run_ernie_image_cli(
                arch_probe,
                text,
                vae,
                options
                    .prompt
                    .as_deref()
                    .expect("ERNIE-Image prompt required"),
                options.steps.unwrap_or(if turbo { 8 } else { 32 }),
                options.resolution.unwrap_or(512),
                options.seed.unwrap_or(0),
                options.cfg_scale.unwrap_or(if turbo { 1.0 } else { 5.0 }),
                options.out.clone().expect("ERNIE-Image --out required"),
                n_threads,
            ));
            return;
        }
    }

    if let Some(z_image_options) = z_image_options {
        if options.cfg_scale.is_some() {
            app::run_or_exit(Err(
                "--cfg-scale is supported for ERNIE-Image and Breeze TTS".into(),
            ));
        }
        let diffusion: Arc<dyn TensorSource> = early_source
            .clone()
            .unwrap_or_else(|| Arc::from(open_or_exit(&options.model, ComponentRole::Llm)));
        let text: Arc<dyn TensorSource> = Arc::from(open_or_exit(
            options
                .text_encoder
                .as_deref()
                .expect("validated Z-Image text encoder"),
            ComponentRole::Llm,
        ));
        let vae: Arc<dyn TensorSource> = Arc::from(open_or_exit(
            options.vae.as_deref().expect("validated Z-Image VAE"),
            ComponentRole::Llm,
        ));
        app::run_or_exit(app::run_z_image_cli(
            diffusion,
            text,
            vae,
            options.prompt.as_deref().expect("validated Z-Image prompt"),
            z_image_options,
            n_threads,
        ));
        return;
    }

    let model_path = options.model.as_path();
    let source: Arc<dyn TensorSource> =
        early_source.unwrap_or_else(|| Arc::from(open_or_exit(model_path, ComponentRole::Llm)));
    let source = match rust_model_inference::models::sophon_realtime::decoder_source(source) {
        Ok(source) => source,
        Err(error) => {
            app::run_or_exit(Err(error));
            return;
        }
    };
    let sophon = rust_model_inference::models::sophon_realtime::is_thinker(source.as_ref());
    let minicpmo = rust_model_inference::models::minicpmo::matches(source.as_ref());
    if !minicpmo {
        if let Err(error) = options.validate_postprocessor() {
            app::run_or_exit(Err(error));
            return;
        }
    }
    if options.audio_mmproj.is_some() && !sophon && !minicpmo {
        app::run_or_exit(Err(
            "--audio-mmproj requires a Sophon thinker or MiniCPM-o 4.5".into(),
        ));
        return;
    }
    if rust_model_inference::models::decision::is_arch(&app::arch_of(source.as_ref())) {
        app::run_or_exit(app::decision::jev::run_jev_cli(
            Some(source.clone()),
            &options,
            n_threads,
        ));
        return;
    }
    if options.decision_thinker.is_some() {
        app::run_or_exit(Err(
            "--decision-thinker requires a THX-02 decision model".into()
        ));
        return;
    }
    app::run_or_exit(
        options.validate_compute_model(
            source
                .metadata("general.architecture")
                .and_then(MetaValue::to_string_val)
                .unwrap_or_default(),
        ),
    );
    // Qwen-Image-2.1 diffusion GGUFs carry no metadata (kv=0), so the route is
    // chosen by tensor-name signature before the metadata-driven LLM path.
    if matches_signature(source.as_ref()) {
        app::init_rayon_global_pool(n_threads);
        app::run_or_exit(app::run_qwen_image_2_1_cli(source, &options, n_threads));
        return;
    }
    let arch = source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .unwrap_or_default();
    let is_kreflux_reward = arch == "qwen35"
        && rust_model_inference::models::qwen35::validate_reward_contract(source.as_ref()).is_ok();
    if options.jev && is_kreflux_reward {
        app::run_or_exit(Err(
            "Kreflux-Reward-9B has a scalar reward head and no LM head; JEV is unsupported".into(),
        ));
        return;
    }
    if options.embedding && is_kreflux_reward {
        app::run_or_exit(Err(
            "Kreflux-Reward-9B is a scalar reward model; --embedding is unsupported".into(),
        ));
        return;
    }
    if arch == "qwen4exp" {
        if options.kv_format_explicit && options.kv_format != app::KvFormat::F32 {
            app::run_or_exit(Err("Qwen4 supports only --kv-cache f32".into()));
            return;
        }
        if options.embedding {
            app::run_or_exit(Err("Qwen4 does not support --embedding".into()));
            return;
        }
        if options.effective_ngram_draft() > 0
            || options
                .dspark_model
                .as_deref()
                .is_some_and(|path| !path.is_empty())
        {
            app::run_or_exit(Err(
                "Qwen4 does not support --dspark-model or --ngram-draft".into(),
            ));
            return;
        }
        if options.effective_mtp_draft() > 0
            && (options.jev || options.rerank || options.tts_model.is_some())
        {
            app::run_or_exit(Err(
                "Qwen4 --mtp-draft is only available for text generation".into(),
            ));
            return;
        }
    }
    if rust_model_inference::models::arktts::is_arktts_arch(&arch) {
        app::run_or_exit(Err(
            "Audio8 TTS requires --tts with its paired --mmproj; text generation and JEV are unsupported".into(),
        ));
        return;
    }
    if arch == "mage_flow" {
        app::run_or_exit(app::run_mage_flow_cli(source, &options, n_threads));
        return;
    }
    if let Err(error) = app::reject_incomplete_z_image_architecture(&arch) {
        app::run_or_exit(Err(error));
        return;
    }

    let (max_tokens, temperature) = app::resolve_cli_generation_options(&options);
    let prompt = options.prompt.as_deref().unwrap_or_default();
    // UniMerge's default thinking policy differs between the 2B and larger releases.
    let unimerge = rust_model_inference::models::unimerge::is_model(source.as_ref());
    let jinja_options = rust_model_inference::prompt::jinja::Options {
        jinja: options.jinja || sophon || unimerge,
        file: options.chat_template_file.clone(),
    };

    let explicit_mmproj = options
        .mmproj
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty());
    if unimerge {
        app::run_or_exit(rust_model_inference::models::unimerge::validate_options(
            &options,
            source.as_ref(),
        ));
        if let Some(path) =
            explicit_mmproj.filter(|_| options.image.is_none() && options.video.is_none())
        {
            let vision = open_or_exit(path, ComponentRole::Mmproj);
            app::run_or_exit(rust_model_inference::models::unimerge::validate_components(
                source.as_ref(),
                vision.as_ref(),
            ));
        }
    }
    if sophon && options.audio.is_none() {
        if let Some(path) = explicit_mmproj {
            let vision = open_or_exit(path, ComponentRole::Mmproj);
            app::run_or_exit(
                rust_model_inference::models::sophon_realtime::validate_vision(vision.as_ref()),
            );
        }
    }
    let tts_model = options
        .tts_model
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty());
    let tts_mmproj = options
        .tts_mmproj
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty());
    if options.voice.is_some() && tts_model.is_some() && !sophon {
        app::run_or_exit(Err(
            "--voice with --tts-model requires a packaged-voice speech model".into(),
        ));
        return;
    }
    let image = options
        .image
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty());
    let audio = options
        .audio
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty());
    let video = options
        .video
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty());

    // Reject media before any alternate CLI route (such as TTS post-processing)
    // can consume the input without passing along the MTP option.
    if arch == "qwen4exp"
        && options.effective_mtp_draft() > 0
        && (image.is_some() || video.is_some() || audio.is_some())
    {
        app::run_or_exit(Err(
            "speculative decoding requires a text-only prompt".into()
        ));
        return;
    }

    if rust_model_inference::models::wall_brain::is_model(source.as_ref()) {
        if options.multiple_videos {
            app::run_or_exit(Err("Wall-Brain accepts only one --video per request".into()));
        } else if options.effective_repetition_penalty() != 1.0 {
            app::run_or_exit(Err(
                "Wall-Brain does not support --repetition-penalty".into()
            ));
        } else if audio.is_some()
            || options.audio_mmproj.is_some()
            || options.embedding
            || options.rerank
            || options.tts
            || tts_model.is_some()
            || tts_mmproj.is_some()
            || options.dump_logits
            || options.chat_template.is_some()
            || options.effective_mtp_draft() > 0
            || options.dspark_model.is_some()
            || options.effective_ngram_draft() > 0
        {
            app::run_or_exit(Err("Wall-Brain supports text, images or video with chat and JEV, without speculative decoding".into()));
        } else if (image.is_some() || video.is_some()) && explicit_mmproj.is_none() {
            app::run_or_exit(Err("Wall-Brain media requires its matching --mmproj".into()));
        } else {
            app::run_or_exit(app::audio_chat::run_cli(source, &options, n_threads));
        }
        return;
    }

    if arch == rust_model_inference::models::edgeinstant::ARCH {
        if options.embedding
            || tts_mmproj.is_some()
            || options.voice.is_some()
            || options.chat_template.is_some()
            || options.rerank
            || (options.tts && options.edgeinstant_voice.is_none())
            || options.dump_logits
            || tts_model.is_some()
            || options.effective_mtp_draft() > 0
            || options.dspark_model.is_some()
            || options.effective_ngram_draft() > 0
        {
            app::run_or_exit(Err(
                "Unsupported EdgeInstant task or speculative decoding option".into(),
            ));
        } else {
            app::run_or_exit(app::audio_chat::run_cli(
                source.clone(),
                &options,
                n_threads,
            ));
        }
        return;
    }

    if unimerge && video.is_some() && options.jev {
        app::run_or_exit(app::audio_chat::run_cli(
            source.clone(),
            &options,
            n_threads,
        ));
        return;
    }

    if minicpmo && tts_model.is_some() {
        app::run_or_exit(app::audio_chat::run_cli(
            source.clone(),
            &options,
            n_threads,
        ));
        return;
    }
    if minicpmo
        && (audio.is_some() || video.is_some() || options.audio_mmproj.is_some())
        && !options.embedding
    {
        let error = if options.bench || options.dump_logits || options.profile {
            Some("audio/video generation is incompatible with --bench, --dump-logits and --profile")
        } else if video.is_some() && image.is_some() {
            Some("choose either --image or --video")
        } else if audio.is_some() && options.audio_mmproj.is_none() {
            Some("--audio requires --audio-mmproj")
        } else if audio.is_none() && video.is_none() {
            Some("pass --audio or --video when using --audio-mmproj without speech output")
        } else {
            None
        };
        if let Some(error) = error {
            app::run_or_exit(Err(format!("MiniCPM-o 4.5: {error}")));
            return;
        }
        app::run_or_exit(app::audio_chat::run_cli(
            source.clone(),
            &options,
            n_threads,
        ));
        return;
    }

    if sophon
        && (audio.is_some()
            || video.is_some()
            || options.audio_mmproj.is_some()
            || tts_model.is_some()
            || options.jev)
        && !options.embedding
    {
        app::run_or_exit(app::audio_chat::run_cli(
            source.clone(),
            &options,
            n_threads,
        ));
        return;
    }

    if arch == "aion_instruct"
        && (explicit_mmproj.is_some()
            || image.is_some()
            || audio.is_some()
            || video.is_some()
            || options.embedding
            || options.dump_logits)
    {
        app::run_or_exit(Err(
            "Aion supports text generation and JEV. Media, projector, embedding and --dump-logits options are unsupported".into(),
        ));
        return;
    }

    if options.jev && (options.embedding || video.is_some() || audio.is_some()) {
        app::run_or_exit(Err(
            "--jev supports --image, not --video, --audio, or --embedding".into(),
        ));
        return;
    }

    if options.embedding && rust_model_inference::models::bge_vl::is_visual(source.as_ref()) {
        if video.is_some() || audio.is_some() {
            app::run_or_exit(Err("BGE visual embedding accepts an image".into()));
            return;
        }
        let started = std::time::Instant::now();
        let embedding = rust_model_inference::models::bge_vl::compute_embedding(
            source.as_ref(),
            prompt,
            image,
            options.threads,
        )
        .unwrap_or_else(|error| {
            eprintln!("Inference error: {error}");
            std::process::exit(1);
        });
        print_embedding(
            &embedding,
            options.embedding_output,
            started.elapsed().as_millis(),
        );
        return;
    }

    if options.embedding && (image.is_some() || video.is_some() || audio.is_some()) {
        if options.transcript_mode.is_some() {
            app::run_or_exit(Err(
                "--transcript-mode is only supported by Cohere Transcribe 2".into(),
            ));
        }
        let started = std::time::Instant::now();
        let result = match app::embeddinggemma_flavor(&app::arch_of(source.as_ref())) {
            Some(TextGgufFlavor::Google) => embeddinggemma2::validate_media_kinds(
                TextGgufFlavor::Google,
                image.is_some(),
                audio.is_some(),
                video.is_some(),
            )
            .and_then(|()| {
                embeddinggemma2::compute_media_embedding(
                    source.clone(),
                    image,
                    audio,
                    prompt,
                    options.threads,
                )
            }),
            Some(TextGgufFlavor::LlamaCpp) => embeddinggemma2::validate_media_kinds(
                TextGgufFlavor::LlamaCpp,
                image.is_some(),
                audio.is_some(),
                video.is_some(),
            )
            .and_then(|()| {
                let mmproj_path = explicit_mmproj.unwrap_or_else(|| {
                    eprintln!("Image embedding requires --mmproj");
                    std::process::exit(1);
                });
                rust_model_inference::format::ggufrs::open_model_source(
                    mmproj_path,
                    rust_model_inference::format::ggufrs::ComponentRole::Mmproj,
                )
                .map_err(|error| {
                    format!("Failed to load mmproj {}: {error}", mmproj_path.display())
                })
                .and_then(|mmproj| {
                    embeddinggemma2::compute_media_embedding_mmproj(
                        source.clone(),
                        Arc::from(mmproj),
                        image,
                        prompt,
                        options.threads,
                    )
                })
            }),
            None => app::run_omni_embedding(
                source.as_ref(),
                explicit_mmproj.unwrap_or_else(|| {
                    eprintln!("media embedding requires --mmproj");
                    std::process::exit(1);
                }),
                image,
                video,
                audio,
                prompt,
                options.threads,
            ),
        };
        let embedding = match result {
            Ok(value) => value,
            Err(error) => {
                eprintln!("Inference error: {error}");
                std::process::exit(1);
            }
        };
        print_embedding(
            &embedding,
            options.embedding_output,
            started.elapsed().as_millis(),
        );
        return;
    }

    if options.rerank {
        if is_kreflux_reward {
            if options
                .mmproj
                .as_deref()
                .is_some_and(|path| !path.as_os_str().is_empty())
            {
                eprintln!(
                    "Inference error: Kreflux-Reward-9B is text-only and does not accept --mmproj"
                );
                std::process::exit(1);
            }
            if options.thinking == Some(true) {
                eprintln!(
                    "Inference error: Kreflux-Reward-9B fixes enable_thinking=false and cannot run with --thinking"
                );
                std::process::exit(1);
            }
            if options.kv_format_explicit && options.kv_format != app::KvFormat::F32 {
                eprintln!("Inference error: Kreflux-Reward-9B currently requires --kv-cache f32");
                std::process::exit(1);
            }
        }
        // Load documents from --rerank-doc (repeatable) and/or
        // --rerank-documents <file>. The CLI validator in
        // `validate_cli_options` already required at least one source;
        // we still re-check for the case where the file is the only
        // source and is unreadable.
        let mut docs: Vec<String> = options.rerank_documents.clone();
        if let Some(path) = &options.rerank_documents_file {
            let text = std::fs::read_to_string(path).unwrap_or_else(|error| {
                eprintln!(
                    "rerank: failed to read documents file {}: {error}",
                    path.display()
                );
                std::process::exit(1);
            });
            for chunk in text.split('\n') {
                if !chunk.is_empty() {
                    docs.push(chunk.to_string());
                }
            }
        }
        // Qwen3/Jina keep the legacy soft word cap. Kreflux-Reward-9B uses
        // its model-card contract instead: tokenize the full rendered chat
        // and left-truncate to `--rerank-max-tokens` (default 4096).
        let max_words = options.rerank_max_tokens.unwrap_or(512);
        let docs: Vec<String> = if is_kreflux_reward || max_words == 0 {
            docs
        } else {
            docs.into_iter()
                .map(|d| {
                    let mut count = 0usize;
                    let mut out = String::with_capacity(d.len());
                    for word in d.split_whitespace() {
                        if count > 0 {
                            out.push(' ');
                        }
                        out.push_str(word);
                        count += 1;
                        if count >= max_words {
                            break;
                        }
                    }
                    out
                })
                .collect()
        };
        let query = options
            .rerank_query
            .as_deref()
            .expect("validated --rerank-query non-empty");
        let scores = match app::run_rerank(
            Arc::clone(&source),
            query,
            &docs,
            n_threads,
            options.rerank_instruction.as_deref(),
            options.rerank_max_tokens,
            prefill_batch_size,
        ) {
            Ok(scores) => scores,
            Err(error) => {
                eprintln!("Inference error: {error}");
                std::process::exit(1);
            }
        };
        // jina-bert-v2 returns raw CLS logits, qwen3 returns softmaxed
        // yes_probabilities, and qwen35 reward returns its raw scalar logit.
        // Only Jina is normalized here; reward scores are intentionally
        // relative within a prompt and are not calibrated probabilities.
        let scores: Vec<f32> = if arch == "jina-bert-v2" {
            scores
                .iter()
                .map(|s| 1.0f32 / (1.0f32 + (-*s).exp()))
                .collect()
        } else {
            scores
        };
        let mut stdout = std::io::stdout().lock();
        use std::io::Write as _;
        let _ = writeln!(stdout, "rank\tidx\trelevance_score");
        let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        for (rank, (idx, score)) in indexed.iter().enumerate() {
            let _ = writeln!(stdout, "{rank}\t{idx}\t{score:.6}");
        }
        let _ = writeln!(stdout, "\n--- documents ---");
        for (rank, (idx, score)) in indexed.iter().enumerate() {
            let snippet: String = docs[*idx]
                .chars()
                .take(120)
                .collect::<String>()
                .replace('\n', " ");
            let _ = writeln!(
                stdout,
                "[rank={rank} idx={idx} score={score:.3}] {snippet}{}",
                if docs[*idx].chars().count() > 120 {
                    "..."
                } else {
                    ""
                }
            );
        }
        return;
    }

    if audio.is_some() {
        let audio_only_qwen3a = if arch == "qwen3vlmoe" {
            qwen3vlmoe_has_audio_only_qwen3a(model_path, explicit_mmproj).unwrap_or_else(|error| {
                eprintln!("Inference error: {error}");
                std::process::exit(1);
            })
        } else {
            false
        };
        let route = dispatch_audio_arch(&arch, audio_only_qwen3a).unwrap_or_else(|error| {
            eprintln!("Inference error: {error}");
            std::process::exit(1);
        });
        if options.transcript_mode.is_some() && route != AudioRoute::Asr {
            app::run_or_exit(Err(
                "--transcript-mode is only supported by Cohere Transcribe 2".into(),
            ));
        }
        app::run_or_exit(validate_audio_route(route, image.is_some()));
        app::run_or_exit(validate_audio_temperature(route, options.temperature));
        if route == AudioRoute::Asr {
            app::run_or_exit(app::run_asr_cli(&options, prefill_batch_size));
            return;
        }
    }

    let sophon_image = sophon && image.is_some() && video.is_none() && !options.embedding;
    if !options.jev
        && (arch == "mage_vl"
            || sophon_image
            || (minicpmo
                && (!prompt.is_empty() || image.is_some() || explicit_mmproj.is_some())
                && !options.bench
                && !options.dump_logits
                && !options.profile))
    {
        if minicpmo && (prompt.is_empty() || options.chat_template.is_some()) {
            app::run_or_exit(Err(
                "MiniCPM-o 4.5 chat requires --prompt and the GGUF template (omit --chat-template)"
                    .into(),
            ));
            return;
        }
        if arch == "mage_vl"
            && (video.is_some()
                || audio.is_some()
                || prompt.is_empty()
                || options.embedding
                || options.bench
                || options.profile
                || options.dump_logits
                || options.chat_template.is_some())
        {
            app::run_or_exit(Err("Mage-VL-Cowork requires --prompt with text/image generation; video, audio, embedding, bench/profile, dump-logits and built-in template presets are unsupported".into()));
            return;
        }
        let mmproj = explicit_mmproj.map(|p| Arc::from(open_or_exit(p, ComponentRole::Mmproj)));
        let tokenizer = Arc::new(
            rust_model_inference::BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
                .unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(1)
                }),
        );
        let runtime_options = app::text::RuntimeOptions::from_model(
            Arc::clone(&source),
            Arc::new(rust_model_inference::ComputePool::new(n_threads)),
            tokenizer,
        )
        .with_compute(options.compute_policy())
        .with_mmproj(mmproj)
        .with_threads(n_threads)
        .with_kv_format(options.kv_format)
        .with_max_context(options.effective_max_context())
        .with_prefill_batch_size(prefill_batch_size);
        app::run_or_exit(app::text::run_chat_runtime_with_options(
            runtime_options,
            prompt,
            image,
            &options,
            &jinja_options,
        ));
    } else if arch == "gemma4" && !options.jev {
        app::run_or_exit(app::text::validate_direct_sampling(&options, arch));
        app::run_or_exit(app::run_multimodal_with_video(
            Arc::clone(&source),
            model_path,
            explicit_mmproj,
            image,
            video,
            audio,
            prompt,
            max_tokens,
            options.temperature.unwrap_or(0.0),
            n_threads,
            prefill_batch_size,
            options.effective_max_context(),
            options.effective_repetition_penalty(),
            &jinja_options,
            options.thinking,
        ));
    } else if !options.jev
        && (image.is_some() || video.is_some() || audio.is_some()
            // A bare --mmproj carries no vision tower to run: the Qwen3-VL
            // multimodal path requires media, and without media this branch
            // falls through to the hybrid trunk, which does not know
            // qwen3vl. Route those models to the text path instead.
            || (explicit_mmproj.is_some()
                && !mmproj_without_media_uses_text_path(&arch, !prompt.is_empty())))
    {
        app::run_or_exit(validate_interactive_mmproj(
            &arch,
            prompt,
            image.is_some() || video.is_some() || audio.is_some(),
            explicit_mmproj.is_some(),
        ));
        // Omni → TTS post-processor pipeline: when both the multimodal
        // media path AND a TTS model + mmproj are present, route the
        // generated reply through the TTS model (Qwen3-TTS or
        // Audio8-TTS-Realistic-Air) to produce a WAV alongside the text.
        // The TTS layer is opt-in so the existing text-only multimodal
        // flow is unchanged for users without a bundled TTS model.
        if let (Some(tts_model_path), Some(tts_mmproj_path)) = (tts_model, tts_mmproj) {
            let wav_out = match options
                .out
                .as_deref()
                .filter(|path| !path.as_os_str().is_empty())
            {
                Some(path) => path,
                None => {
                    eprintln!("Inference error: --tts-model and --tts-mmproj require --out <wav>");
                    std::process::exit(1);
                }
            };
            let language = options.language.as_deref().unwrap_or("en");
            app::run_or_exit(app::run_multimodal_with_tts_postproc(
                Arc::clone(&source),
                model_path,
                explicit_mmproj,
                image,
                video,
                audio,
                prompt,
                max_tokens,
                // Pass the raw flag: the Omni reply keeps the greedy
                // fallback for media prompts, the TTS stage keeps its own
                // model default when the user did not choose one.
                options.temperature,
                options.threads,
                prefill_batch_size,
                options.effective_max_context(),
                options.effective_repetition_penalty(),
                tts_model_path,
                tts_mmproj_path,
                wav_out,
                language,
                options.thinking,
            ));
            return;
        }
        app::run_or_exit(app::text::validate_direct_sampling(&options, arch));
        app::run_or_exit(validate_speculative_arch(arch, &options));
        app::run_or_exit(app::run_multimodal_with_video_and_mtp(
            Arc::clone(&source),
            model_path,
            explicit_mmproj,
            image,
            video,
            audio,
            prompt,
            max_tokens,
            temperature,
            options.threads,
            prefill_batch_size,
            options.effective_max_context(),
            options.effective_repetition_penalty(),
            // The thinking flag rides in its own slot, right after the
            // repetition penalty -- not at the end of the list.
            options.thinking,
            options.effective_mtp_draft(),
            options.dspark_model.as_deref().map(Path::new),
            options.effective_ngram_draft(),
            options.effective_ngram_lookup(),
            &jinja_options,
        ));
    } else if options.jev && options.gliner2_decide {
        // GLiNER2.5-Decide: the encoder and the classifier live in one GGUF, so
        // --model alone selects it. The task mapping comes from
        // --gliner2-schema, or from --jev-question + --jev-option so the plain
        // A/B/C shell still works. `build_jev_inputs` is not used: it insists
        // on a --jev-question, which --gliner2-schema does not need.
        let context = match options.jev_context.clone() {
            Some(context) => context,
            None => {
                app::run_or_exit(Err("--jev requires --jev-context <text>".into()));
                unreachable!()
            }
        };
        if options.gliner2_schema.is_none() && options.jev_questions.is_empty() {
            app::run_or_exit(Err(
                "--gliner2-decide needs --gliner2-schema, or at least one --jev-option".to_string(),
            ));
        }
        let questions: Vec<app::JevQuestionInput> = options
            .jev_questions
            .iter()
            .map(|question| app::JevQuestionInput {
                text: question.text.clone(),
                options: question.options.clone(),
            })
            .collect();
        let schema = app::unwrap_or_exit(app::gliner2_schema(&options, &questions));
        let tasks = app::unwrap_or_exit(
            app::parse_schema(&schema).map_err(|error| format!("--gliner2-schema: {error}")),
        );
        app::run_or_exit(app::run_gliner2_decision(
            source,
            &tasks,
            &context,
            options.threads,
            options.jev_output_json,
        ));
    } else if options.jev && options.gliner2_boundary {
        // GLiNER2.5 BoundaryExtractor: same flag surface as --gliner2-decide,
        // but the schema declares fields to *extract* rather than labels to
        // classify, so the parser differs and the output is spans.
        let context = match options.jev_context.clone() {
            Some(context) => context,
            None => {
                app::run_or_exit(Err("--jev requires --jev-context <text>".into()));
                unreachable!()
            }
        };
        let schema: serde_json::Value = match options.gliner2_schema.clone() {
            Some(raw) => app::unwrap_or_exit(
                serde_json::from_str(&raw).map_err(|error| format!("--gliner2-schema: {error}")),
            ),
            None => {
                app::run_or_exit(Err("--gliner2-boundary needs --gliner2-schema, e.g. \
                     '{\"entities\":[\"person\",\"location\"]}' or \
                 '{\"classifications\":[{\"task\":\"topic\",\"labels\":[\"a\",\"b\"]}]}'"
                    .to_string()));
                unreachable!()
            }
        };
        let (tasks, kinds) = app::unwrap_or_exit(
            app::parse_boundary_schema(&schema)
                .map_err(|error| format!("--gliner2-schema: {error}")),
        );
        app::run_or_exit(app::run_gliner2_boundary(
            source,
            &tasks,
            &kinds,
            &context,
            options.threads,
            app::BoundaryDecodeOptions {
                threshold: None,
                // A `json_structures` group only becomes a record when the schema
                // annotates it with a `mode`; without this the record head never
                // runs.
                record_metadata: schema.get("record_metadata"),
                field_metadata: schema.get("field_metadata"),
                entity_metadata: schema.get("entity_metadata"),
                relation_metadata: schema.get("relation_metadata"),
                schema: Some(&schema),
                output_json: options.jev_output_json,
            },
        ));
    } else if options.jev && options.clm_head.is_some() {
        // CLM: one encoder + a projection-head file, scored by cosine
        // instead of a label logit.  Same --jev flag family, so the
        // surface does not fork.
        let head = options.clm_head.clone().unwrap();
        match app::build_jev_inputs(&options) {
            Ok(Some(app::JevInputs::Grouped {
                context, questions, ..
            })) => app::run_or_exit(Err(
                "--clm-head does not support --jev-multi / --jev-block".to_string()
            )),
            Ok(Some(app::JevInputs::Single {
                context, questions, ..
            })) => app::run_or_exit(app::run_clm_decision(
                source,
                &head,
                &context,
                &questions,
                options.threads,
                options.jev_output_json,
            )),
            Ok(None) => app::run_or_exit(Err("--jev requires --jev-context".into())),
            Err(e) => app::run_or_exit(Err(e)),
        }
    } else if options.jev {
        if arch == "mage_vl" {
            if let Some(path) = explicit_mmproj {
                app::run_or_exit(
                    open_model_source(path, ComponentRole::Mmproj)
                        .map_err(|e| e.to_string())
                        .and_then(|vision| {
                            rust_model_inference::models::mage_vl::validate_components(
                                source.as_ref(),
                                vision.as_ref(),
                            )
                        }),
                );
            }
        }
        match app::build_jev_inputs(&options) {
            Ok(Some(app::JevInputs::Grouped {
                context,
                questions,
                mode,
            })) => {
                if let Some(image) = image {
                    app::run_or_exit(app::run_jev_grouped_image_decision(
                        source.clone(),
                        &context,
                        &questions,
                        mode,
                        n_threads,
                        prefill_batch_size,
                        options.jev_output_json,
                        explicit_mmproj,
                        image,
                        jinja_options.clone(),
                        options.effective_max_context(),
                    ));
                    return;
                }
                app::run_or_exit(app::run_jev_grouped_decision(
                    source.clone(),
                    &context,
                    &questions,
                    mode,
                    n_threads,
                    prefill_batch_size,
                    options.jev_output_json,
                    jinja_options.clone(),
                    options.effective_max_context(),
                ));
            }
            Ok(Some(app::JevInputs::Single {
                context,
                questions,
                positive,
            })) => {
                app::run_or_exit(app::run_jev_decision(
                    source.clone(),
                    &context,
                    &questions,
                    positive.as_deref(),
                    n_threads,
                    prefill_batch_size,
                    options.jev_output_json,
                    explicit_mmproj,
                    image,
                    jinja_options.clone(),
                    options.effective_max_context(),
                ));
            }
            Ok(None) => {}
            Err(e) => {
                app::run_or_exit(Err(e));
                return;
            }
        }
        return;
    } else if options.embedding && prompt.is_empty() {
        // An empty `--prompt` under `--embedding` used to fall through this
        // whole chain into `run_interactive`, which then blocked on stdin and
        // exited 0 having printed nothing but the interactive banner. An
        // embedding model has no interactive mode, so make it an error instead
        // of a silent mode switch.
        app::run_or_exit(Err(
            "--embedding requires a non-empty --prompt (interactive mode is not \
             available for embedding models)"
                .into(),
        ));
        return;
    } else if !prompt.is_empty() {
        app::run_or_exit(validate_speculative_arch(arch, &options));
        if matches!(
            arch,
            "qwen35" | "qwen35moe" | "qwen4exp" | "edge0" | "sensenova_loop" | "ace_music"
        ) {
            app::run_or_exit(app::text::validate_direct_sampling(&options, arch));
            // `--mtp-draft` turns the decode into a speculative one: the
            // MTP draft head proposes tokens and the target verifies them.
            app::run_or_exit(app::run_multimodal_with_video_and_mtp(
                Arc::clone(&source),
                model_path,
                None,
                None,
                video,
                None,
                prompt,
                max_tokens,
                temperature,
                options.threads,
                prefill_batch_size,
                options.effective_max_context(),
                options.effective_repetition_penalty(),
                options.thinking,
                options.effective_mtp_draft(),
                options.dspark_model.as_deref().map(std::path::Path::new),
                options.effective_ngram_draft(),
                options.effective_ngram_lookup(),
                &jinja_options,
            ));
        } else if options.embedding {
            app::run_embedding(
                source.as_ref(),
                prompt,
                options.threads,
                options.kv_format,
                options.embedding_output,
            );
        } else if arch == "qwen3vl"
            && !sophon
            && (!rust_model_inference::models::qwen3::is_wevisone(source.as_ref())
                || options.dump_logits
                || options.bench
                || options.profile)
        {
            app::run_or_exit(app::text::validate_direct_sampling(&options, arch));
            app::run_or_exit(app::validate_qwen3vl_decoder_mode(
                &arch,
                options.dump_logits,
                options.bench,
                options.profile,
                // The shared Qwen3-VL text path always runs with F16 KV, so
                // an F32 request only conflicts when the user asked for it.
                if options.kv_format_explicit {
                    options.kv_format
                } else {
                    app::KvFormat::F16
                },
                false,
            ));
            app::run_or_exit(app::run_shared_inference(
                std::sync::Arc::clone(&source),
                prompt,
                max_tokens,
                temperature,
                options.threads,
                options.thinking.unwrap_or(false),
                prefill_batch_size,
                options.effective_repetition_penalty(),
            ));
        } else {
            app::run_or_exit(app::text::run_cli_inference(
                source.clone(),
                prompt,
                &options,
                prefill_batch_size,
                &jinja_options,
                options.dspark_model.as_deref().map(Path::new),
            ));
        }
    } else {
        app::run_or_exit(app::text::validate_direct_sampling(&options, arch));
        if options.compute_policy() == rust_model_inference::compute::ComputePolicy::Vulkan {
            app::run_or_exit(Err(
                "--compute vulkan requires --prompt; interactive mode is not migrated".into(),
            ));
            return;
        }
        app::run_or_exit(app::validate_qwen3vl_decoder_mode(
            &arch,
            options.dump_logits,
            options.bench,
            options.profile,
            options.kv_format,
            true,
        ));
        // Qwen3.5 (qwen35) ships its own dense transformer; the generic
        // qwen3 text dispatch would fail to load it because the
        // per-layer tensor names differ (`blk.{i}.attn_norm` only, no
        // `ffn_norm`).  Mirror `run_interactive` so the chat template,
        // tokenizer and prompt token ids line up with the rest of the
        // qwen35 family; the qwen35 multimodal stack handles the
        // image-less case (it just skips the vision stage).
        // The speculative-decode flags have no interactive implementation;
        // gate them here instead of letting the interactive loop drop them
        // silently (the arch rules are the prompt mode's / the runtime's).
        if options.effective_mtp_draft() > 0
            || options.dspark_model.is_some()
            || options.effective_ngram_draft() > 0
        {
            app::run_or_exit(Err(
                "speculative decoding (--mtp-draft / --dspark-model / --ngram-draft) is \
                 not available in interactive mode; use --prompt or --serve"
                    .into(),
            ));
            return;
        }
        if matches!(
            arch,
            "qwen35" | "qwen35moe" | "qwen4exp" | "edge0" | "sensenova_loop"
        ) {
            app::run_or_exit(app::run_interactive_qwen35(
                Arc::clone(&source),
                model_path,
                max_tokens,
                temperature,
                options.threads,
                prefill_batch_size,
                options.effective_max_context(),
                options.effective_repetition_penalty(),
                &jinja_options,
                options.thinking,
            ));
            return;
        }
        app::run_or_exit(app::run_interactive(
            source.clone(),
            max_tokens,
            temperature,
            options.threads,
            prefill_batch_size,
            options.effective_repetition_penalty(),
            &jinja_options,
            options.thinking,
        ));
    }
}

fn open_or_exit(path: &Path, role: ComponentRole) -> Box<dyn TensorSource> {
    open_model_source(path, role).unwrap_or_else(|error| {
        eprintln!(
            "Failed to load {} component from {}: {error}",
            match role {
                ComponentRole::Llm => "LLM",
                ComponentRole::Mmproj => "mmproj",
            },
            path.display(),
        );
        std::process::exit(1);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pig_architecture_requires_complete_z_image_route() {
        assert_eq!(
            app::reject_incomplete_z_image_architecture("pig").unwrap_err(),
            "Z-Image model requires --text-encoder, --vae, --prompt, and --out"
        );
    }

    #[test]
    fn dedicated_pipelines_dispatch_before_main_model_open() {
        assert_eq!(
            dispatch_mode(&app::CliOptions {
                timestral_request: Some("series.json".into()),
                ..app::CliOptions::default()
            }),
            DispatchMode::Timestral
        );
        assert_eq!(
            dispatch_mode(&app::CliOptions {
                astronex: true,
                ..app::CliOptions::default()
            }),
            DispatchMode::Astronex
        );
        assert_eq!(
            dispatch_mode(&app::CliOptions {
                dreamx: true,
                ..app::CliOptions::default()
            }),
            DispatchMode::DreamX
        );
        assert_eq!(
            dispatch_mode(&app::CliOptions {
                tts: true,
                ..app::CliOptions::default()
            }),
            DispatchMode::Tts
        );
        assert_eq!(
            dispatch_mode(&app::CliOptions {
                yue2: true,
                ..app::CliOptions::default()
            }),
            DispatchMode::Yue2
        );
        assert_eq!(
            dispatch_mode(&app::CliOptions {
                audio: Some("speech.wav".into()),
                ..app::CliOptions::default()
            }),
            DispatchMode::Model
        );
    }

    #[test]
    fn architecture_aware_audio_dispatch_preserves_asr() {
        assert_eq!(
            dispatch_audio_arch("funasr_nano", false).unwrap(),
            AudioRoute::Asr
        );
        assert_eq!(
            dispatch_audio_arch("qwen3vl", false).unwrap(),
            AudioRoute::Asr
        );
        assert_eq!(
            dispatch_audio_arch("cohere_asr_v2", false).unwrap(),
            AudioRoute::Asr
        );
        assert_eq!(
            dispatch_audio_arch("qwen3vlmoe", true).unwrap(),
            AudioRoute::Asr
        );
        assert_eq!(
            dispatch_audio_arch("qwen3vlmoe", false).unwrap(),
            AudioRoute::Multimodal
        );
        assert_eq!(
            dispatch_audio_arch("hy_v3", false).unwrap(),
            AudioRoute::Asr
        );
        assert_eq!(
            dispatch_audio_arch("audio8_asr_infinite", false).unwrap(),
            AudioRoute::Asr
        );
        assert_eq!(
            dispatch_audio_arch("gemma4", false).unwrap(),
            AudioRoute::Gemma4
        );
        assert!(dispatch_audio_arch("llama", false).is_err());
    }

    struct MetadataSource(Vec<(&'static str, MetaValue)>);

    impl TensorSource for MetadataSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.0
                .iter()
                .find_map(|(name, value)| (*name == key).then_some(value))
        }

        fn tensor_info(&self, _name: &str) -> Option<&rust_model_inference::TensorInfo> {
            None
        }

        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn only_audio_only_qwen3a_selects_search_asr() {
        let audio_only = MetadataSource(vec![
            ("clip.has_audio_encoder", MetaValue::Bool(true)),
            (
                "clip.audio.projector_type",
                MetaValue::String("qwen3a".into()),
            ),
        ]);
        assert!(is_audio_only_qwen3a(&audio_only));

        let full_omni = MetadataSource(vec![
            ("clip.has_audio_encoder", MetaValue::Bool(true)),
            ("clip.has_vision_encoder", MetaValue::Bool(true)),
            (
                "clip.audio.projector_type",
                MetaValue::String("qwen3a".into()),
            ),
        ]);
        assert!(!is_audio_only_qwen3a(&full_omni));

        let vision_only = MetadataSource(vec![
            ("clip.has_vision_encoder", MetaValue::Bool(true)),
            (
                "clip.audio.projector_type",
                MetaValue::String("qwen3vl_merger".into()),
            ),
        ]);
        assert!(!is_audio_only_qwen3a(&vision_only));
    }

    #[test]
    fn asr_audio_route_rejects_images() {
        assert!(validate_audio_route(AudioRoute::Asr, true).is_err());
        assert!(validate_audio_route(AudioRoute::Asr, false).is_ok());
        assert!(validate_audio_route(AudioRoute::Gemma4, true).is_ok());
    }

    #[test]
    fn only_asr_routes_keep_greedy_audio_validation() {
        assert!(validate_audio_temperature(AudioRoute::Asr, Some(0.1)).is_err());
        assert!(validate_audio_temperature(AudioRoute::Multimodal, Some(0.1)).is_ok());
    }

    #[test]
    fn ordinary_model_dispatch_stays_in_main() {
        assert_eq!(
            dispatch_mode(&app::CliOptions::default()),
            DispatchMode::Model
        );
    }

    #[test]
    fn only_text_generation_defers_sampling_to_the_loaded_decoder() {
        let options = |extra: &[&str]| {
            let args = ["rmi", "--model", "model.gguf", "--seed", "7"]
                .into_iter()
                .chain(extra.iter().copied())
                .map(str::to_owned)
                .collect::<Vec<_>>();
            app::parse_cli_options(&args).unwrap()
        };
        let cli = options(&["--prompt", "hello", "--top-k", "0", "--top-p", "0.8"]);
        let deferred = sampling_before_dispatch(&cli, Some("text"));
        assert_eq!(deferred, None);
        app::validate_cli_options_with_sampling(&cli, deferred).unwrap();
        assert!(app::z_image_cli_options_with_sampling(&cli, deferred)
            .unwrap()
            .is_none());
        assert_eq!(
            sampling_before_dispatch(&cli, None),
            Some(RankedSampling::NONE)
        );
        let edge = rust_model_inference::models::edgeinstant::ARCH;
        assert_eq!(
            sampling_before_dispatch(&options(&["--audio", "in.wav"]), Some(edge)),
            Some(rust_model_inference::models::edgeinstant::RANKED_SAMPLING)
        );
        for extra in [
            &["--jev"][..],
            &["--serve"],
            &["--embedding"],
            &["--rerank"],
            &["--tts"],
            &["--duplex"],
            &["--audio", "in.wav"],
            &["--video", "in.mp4"],
            &["--audio-mmproj", "audio.gguf"],
            &["--tts-model", "talker.gguf"],
            &["--text-encoder", "encoder.gguf", "--vae", "vae.gguf"],
        ] {
            assert_eq!(
                sampling_before_dispatch(&options(extra), Some("text")),
                Some(RankedSampling::NONE),
                "{extra:?}"
            );
        }
    }

    #[test]
    fn qwen4_is_a_target_for_mtp_only() {
        let mut options = app::CliOptions {
            mtp_draft: Some(2),
            ..app::CliOptions::default()
        };
        assert!(validate_speculative_arch("qwen4exp", &options).is_ok());
        options.ngram_draft = Some(16);
        assert!(validate_speculative_arch("qwen4exp", &options)
            .unwrap_err()
            .contains("--ngram-draft"));
        options.ngram_draft = None;
        options.dspark_model = Some("draft.gguf".into());
        assert!(validate_speculative_arch("qwen4exp", &options)
            .unwrap_err()
            .contains("--dspark-model"));
    }

    #[test]
    fn interactive_entry_rejects_mmproj_instead_of_dropping_it() {
        // TODO-056 entry matrix: no prompt + no media is the interactive
        // REPL.  A bare projector used to be swallowed by the multimodal
        // branch and turn into one empty-prompt generation.
        let error = validate_interactive_mmproj("qwen35", "", false, true).unwrap_err();
        assert!(error.contains("--mmproj"), "{error}");
        assert!(error.contains("interactive"), "{error}");

        // Prompt or media means this is a one-shot multimodal request, which
        // the multimodal pipeline serves with the projector.
        assert!(validate_interactive_mmproj("qwen35", "hello", false, true).is_ok());
        assert!(validate_interactive_mmproj("qwen35", "", true, true).is_ok());
        // Without a projector there is nothing to drop.
        assert!(validate_interactive_mmproj("qwen35", "", false, false).is_ok());
        // qwen3vl has its own interactive-mode rejection, so keep that path's
        // existing error rather than shadowing it with this one.
        assert!(validate_interactive_mmproj("qwen3vl", "", false, true).is_ok());
    }

    #[test]
    fn a_bare_mmproj_routes_the_verified_archs_to_the_text_path() {
        // TODO-048: qwen2vl's text path was verified on real weights
        // (Qwen2.5-VL-3B-Instruct-Q8_0), so a projector with no media must
        // not send it into the multimodal branch, which does not know it.
        assert!(mmproj_without_media_uses_text_path("qwen2vl", true));
        assert!(mmproj_without_media_uses_text_path("qwen3vl", true));
        // qwen3vlmoe's MoE text path was never verified: keep the clear
        // error instead of a silent wrong answer.
        assert!(!mmproj_without_media_uses_text_path("qwen3vlmoe", true));
        assert!(!mmproj_without_media_uses_text_path("qwen35", true));
        // The interactive entry still reports the projector (TODO-056);
        // only qwen3vl keeps its own rejection for that case.
        assert!(!mmproj_without_media_uses_text_path("qwen2vl", false));
        assert!(mmproj_without_media_uses_text_path("qwen3vl", false));
        let error = validate_interactive_mmproj("qwen2vl", "", false, true).unwrap_err();
        assert!(error.contains("--mmproj"), "{error}");
        assert!(error.contains("interactive"), "{error}");
    }
}
