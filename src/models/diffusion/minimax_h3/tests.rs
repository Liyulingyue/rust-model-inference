use super::*;
use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
use std::collections::HashMap;

#[test]
fn swiglu_reads_gate_before_value_in_each_row() {
    let output = swiglu(vec![0., 1., 3., 4., -1., 2., 5., 6.], 2);
    assert_eq!(output.len(), 4);
    for (actual, expected) in output.iter().zip([0., 2.9242344, -1.3447071, 10.569565]) {
        assert!((actual - expected).abs() < 1e-5);
    }
}

#[derive(Default)]
struct Stub {
    meta: HashMap<String, MetaValue>,
    tensor: Option<TensorInfo>,
}
impl TensorSource for Stub {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.meta.get(key)
    }
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor.as_ref().filter(|t| t.name == name)
    }
    fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
        None
    }
}

#[test]
fn explicit_model_contract_rejects_wrong_layer_and_missing_or_mixed_components() {
    let mut s = Stub::default();
    assert!(!matches_model(&s));
    for (key, val) in [
        ("general.architecture", "minimax_h3"),
        ("minimax_h3.revision", weights::REVISION),
        ("minimax_h3.partition", "fl2va"),
        ("minimax_h3.format", "q8_0"),
    ] {
        s.meta.insert(key.into(), MetaValue::String(val.into()));
    }
    assert!(matches_model(&s));
    for (key, val) in [
        ("text_layer", 64),
        ("block_count", 50),
        ("embedding_length", 5376),
    ] {
        s.meta
            .insert(format!("minimax_h3.{key}"), MetaValue::Uint64(val));
    }
    assert!(weights::metadata(&s).unwrap_err().contains("text_layer"));
    s.meta
        .insert("minimax_h3.text_layer".into(), MetaValue::Float32(50.75));
    assert!(weights::metadata(&s).is_err());
    s.meta
        .insert("minimax_h3.text_layer".into(), MetaValue::Uint64(50));
    s.meta
        .insert("general.file_type".into(), MetaValue::Uint32(14));
    assert!(weights::metadata(&s).unwrap_err().contains("file_type"));
    s.meta
        .insert("general.file_type".into(), MetaValue::Uint32(7));
    let (variant, format) = weights::metadata(&s).unwrap();
    assert_eq!(variant, Variant::Fl2va);
    assert_eq!(format, GGMLType::Q8_0);
    let plan = weights::schema(variant);
    assert!(plan.contains_key("fl2va.blocks.49.mlp.fc1.weight"));
    assert!(!plan.contains_key("ref2va.blocks.49.mlp.fc1.weight"));
    assert!(!plan.contains_key("text.layers.50.mlp.down_proj.weight"));
    assert!(plan.contains_key("audio.decoder.conv_post.weight"));
    assert!(weights::check(&s, "video.latents_std", &[24], format)
        .unwrap_err()
        .contains("video.latents_std"));
    s.tensor = Some(TensorInfo {
        name: "video.latents_std".into(),
        dims: vec![32],
        ggml_type: GGMLType::F32,
        offset: 0,
    });
    assert!(weights::check(&s, "video.latents_std", &[24], format)
        .unwrap_err()
        .contains("shape"));
    s.tensor.as_mut().unwrap().dims = vec![24];
    assert!(weights::check(&s, "video.latents_std", &[24], format)
        .unwrap_err()
        .contains("data"));
    s.tensor.as_mut().unwrap().ggml_type = GGMLType::F16;
    assert!(weights::check(&s, "video.latents_std", &[24], format)
        .unwrap_err()
        .contains("type"));
    s.meta.insert(
        "minimax_h3.partition".into(),
        MetaValue::String("unknown".into()),
    );
    assert!(weights::metadata(&s).is_err());
}

#[test]
#[ignore = "set H3_TOKENIZER to the pinned tokenizer.json"]
fn raw_prompt_matches_official_qwen2_fast_with_h3_specials() {
    let json = std::fs::read_to_string(std::env::var("H3_TOKENIZER").unwrap()).unwrap();
    let t = weights::tokenizer(&json).unwrap();
    let tokens = t
        .encode(" A\n你好 🌟<d>hi</d><|lyrics_start|>", false)
        .unwrap();
    assert_eq!(
        tokens.get_ids(),
        &[362, 198, 108386, 11162, 234, 253, 151669, 6023, 151670, 151672]
    );
}

#[test]
fn schema_covers_every_exported_component() {
    for variant in [Variant::Fl2va, Variant::Ref2va] {
        let plan = weights::schema(variant);
        for (prefix, n) in [
            ("audio.", 917),
            ("video.", 561),
            ("vision.", 351),
            ("text.", 551),
            (variant.name(), 535),
        ] {
            assert_eq!(
                plan.keys().filter(|k| k.starts_with(prefix)).count(),
                n,
                "{prefix}"
            );
        }
    }
}

#[test]
fn checks_every_storage_class_including_non_k_modulation() {
    let plan = weights::schema(Variant::Fl2va);
    let name = "fl2va.blocks.0.adaln_proj.linear.weight";
    for format in [
        GGMLType::F32,
        GGMLType::F16,
        GGMLType::BF16,
        GGMLType::Q8_0,
        GGMLType::Q4_0,
        GGMLType::Q4_1,
        GGMLType::Q4K,
        GGMLType::Q5K,
        GGMLType::Q6K,
    ] {
        let dtype = |key: &str| weights::storage(key, &plan[key], format);
        assert_eq!(dtype("text.embed_tokens.weight"), format);
        assert_eq!(dtype("fl2va.condition_proj.weight"), format);
        for key in [
            "fl2va.audio_patch_proj.weight",
            "fl2va.video_patch_proj.weight",
            "fl2va.time_embedder.proj_in.weight",
            "fl2va.time_embedder.proj_out.weight",
            "fl2va.final_layer.video_out.weight",
            "fl2va.final_layer.audio_out.weight",
        ] {
            assert_eq!(dtype(key), GGMLType::F32, "{key}");
        }
        let vision = match format {
            GGMLType::F32 | GGMLType::F16 => format,
            _ => GGMLType::BF16,
        };
        assert_eq!(dtype("vision.patch_embed.proj.weight"), vision);
        assert_eq!(dtype("vision.blocks.0.mlp.linear_fc2.weight"), vision);
        assert_eq!(dtype("vision.pos_embed.weight"), GGMLType::F32);
        assert_eq!(dtype("audio.mean_proj.weight"), GGMLType::F32);
        assert_eq!(
            dtype(name),
            if matches!(format, GGMLType::Q4K | GGMLType::Q5K | GGMLType::Q6K) {
                GGMLType::Q8_0
            } else {
                format
            }
        );
        let bytes: u64 = plan
            .iter()
            .map(|(key, d)| {
                let (block, bytes) = dtype(key).type_traits();
                assert_eq!(d[0] % block as u64, 0, "{key}");
                d.iter().product::<u64>() / block as u64 * bytes as u64
            })
            .sum();
        eprintln!("{format:?} tensor payload {bytes} bytes");
    }
}

fn fixture(name: &str) -> Vec<f32> {
    let dir = std::path::PathBuf::from(std::env::var("H3_FIXTURES").unwrap());
    let bytes = std::fs::read(dir.join(format!("{name}.f32"))).unwrap();
    let (samples, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty(), "truncated fixture {name}");
    samples.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

#[test]
#[ignore = "requires clocks.f32 from the pinned MiniMaxH3Scheduler"]
fn dual_clocks_match_diffusers_over_all_grid_sizes() {
    let expected = fixture("clocks");
    let mut reference = expected.iter();
    for shift in [3., 12., 4.3, 1.7] {
        let mut peak = 0_f32;
        for points in 2..=1000 {
            let grid = layout::schedule(points, shift);
            assert_eq!(grid.len(), points);
            assert!(grid.windows(2).all(|w| w[0] > w[1]));
            for (step, &sigma) in grid[..points - 1].iter().enumerate() {
                let t = *reference.next().expect("truncated clocks fixture");
                let error = (1. - sigma - t).abs() / t.abs().max(0.01);
                assert!(error <= 1e-6, "{shift} {points} {step}: {error}");
                peak = peak.max(error);
            }
        }
        eprintln!("shift={shift} max scaled time error={peak}");
    }
    assert_eq!(reference.len(), 0);
}

fn presentation() -> serde_json::Value {
    let path = std::path::PathBuf::from(std::env::var("H3_FIXTURES").unwrap()).join("tokens.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}
fn relative(name: &str, actual: &[f32], reference: &[f32], limit: f64) {
    assert_eq!(actual.len(), reference.len(), "{name}");
    assert!(
        !actual.is_empty() && actual.iter().chain(reference).all(|v| v.is_finite()),
        "invalid samples for {name}"
    );
    let norm = |x: &[f32]| x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    let err: Vec<_> = actual.iter().zip(reference).map(|(a, b)| a - b).collect();
    let rel = norm(&err) / norm(reference).max(1e-12);
    let cos = actual
        .iter()
        .zip(reference)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum::<f64>()
        / (norm(actual) * norm(reference)).max(1e-12);
    let max = err.iter().map(|v| v.abs()).fold(0f32, f32::max);
    eprintln!(
        "{name}: n={} rel_rmse={rel} max_abs={max} cosine={cos}",
        actual.len()
    );
    assert!(rel <= limit, "{name} relative error {rel} > {limit}");
}

fn device() -> crate::compute::ComputePolicy {
    use crate::compute::ComputePolicy;
    match std::env::var("H3_COMPUTE").as_deref() {
        Ok("vulkan") => ComputePolicy::Vulkan,
        Ok("auto") => ComputePolicy::Auto,
        Ok("cpu") | Err(std::env::VarError::NotPresent) => ComputePolicy::Cpu,
        _ => panic!("H3_COMPUTE must be cpu, auto or vulkan"),
    }
}

#[test]
#[ignore = "requires H3_AUDIO shard and H3_FIXTURES from tools/oracle/minimax_h3/components.py"]
fn audio_vae_matches_diffusers() {
    let policy = device();
    let _guard = policy.configure_cli().unwrap();
    let gguf = crate::GGUFLoader::from_file(std::env::var("H3_AUDIO").unwrap()).unwrap();
    let mut plan = weights::schema(Variant::Fl2va);
    plan.retain(|name, _| name.starts_with("audio."));
    let g = weights::Graph::load(
        &gguf,
        &plan,
        GGMLType::F32,
        std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(8)),
        policy,
    )
    .unwrap();
    let interleave = |v: Vec<f32>| {
        let (a, b) = v.split_at(v.len() / 2);
        a.iter()
            .zip(b)
            .flat_map(|(&x, &y)| [x, y])
            .collect::<Vec<_>>()
    };
    let pcm = interleave(fixture("audio.input"));
    let t = std::time::Instant::now();
    let z = audio::encode(&g, &pcm).unwrap();
    eprintln!("audio encode {:?}", t.elapsed());
    let expected = fixture("audio.encoded");
    relative("audio.encode", &z, &expected, 0.005);
    let t = std::time::Instant::now();
    let samples = audio::decode(&g, &expected).unwrap();
    eprintln!("audio decode {:?}", t.elapsed());
    relative(
        "audio.decode",
        &samples,
        &interleave(fixture("audio.decoded")),
        0.03,
    );
}

#[test]
#[ignore = "set H3_VISION shard and H3_FIXTURES from tools.oracle.minimax_h3.conditioning"]
fn vision_matches_transformers() {
    let policy = device();
    let _guard = policy.configure_cli().unwrap();
    let gguf = crate::GGUFLoader::from_file(std::env::var("H3_VISION").unwrap()).unwrap();
    let mut plan = weights::schema(Variant::Fl2va);
    plan.retain(|name, _| name.starts_with("vision."));
    let format = gguf
        .tensor_info("vision.patch_embed.proj.weight")
        .unwrap()
        .ggml_type;
    let g = weights::Graph::load(
        &gguf,
        &plan,
        format,
        std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(8)),
        policy,
    )
    .unwrap();
    let frames = Frames {
        height: 256,
        width: 256,
        rgb: (0..256 * 256 * 3).map(|i| (i % 251) as u8).collect(),
    };
    let (patches, h, w) = vision::patches(&frames, [0, 0], 1).unwrap();
    relative("vision.input", &patches, &fixture("vision.input"), 1e-6);
    let t = std::time::Instant::now();
    let v = vision::encode(&g, &patches, h, w).unwrap();
    eprintln!("vision {:?}", t.elapsed());
    for (i, deep) in v.deep.iter().enumerate() {
        let name = format!("vision.deep.{i}");
        relative(&name, deep, &fixture(&name), 0.005);
    }
    relative("vision.merged", &v.merged, &fixture("vision.merged"), 0.005);
}

/// A partial export for diagnosing the conditioner independently of either
/// diffusion checkpoint. Production always opens a complete split GGUF.
struct TextShards(Vec<crate::GGUFLoader>);
impl TensorSource for TextShards {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.0[0].metadata(key)
    }
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.0.iter().find_map(|s| s.tensor_info(name))
    }
    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.0.iter().find_map(|s| s.tensor_slice(name))
    }
}
impl TextShards {
    fn open() -> Self {
        Self(
            std::env::split_paths(&std::env::var_os("H3_TEXT").unwrap())
                .map(|p| crate::GGUFLoader::from_file(p).unwrap())
                .collect(),
        )
    }
    fn graph(
        &self,
        policy: crate::compute::ComputePolicy,
    ) -> (weights::Graph<'_>, usize, GGMLType) {
        let layers = match self.0.len() {
            1 => 3,
            11 => 50,
            _ => panic!("set H3_TEXT to shard 14, or 14 through 24 for all 50 layers"),
        };
        let mut plan = weights::schema(Variant::Fl2va);
        plan.retain(|name, _| {
            name.starts_with("text.embed_tokens.")
                || (0..layers).any(|i| name.starts_with(&format!("text.layers.{i}.")))
        });
        let format = self
            .tensor_info("text.embed_tokens.weight")
            .unwrap()
            .ggml_type;
        let pool = std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(8));
        (
            weights::Graph::load(self, &plan, format, pool, policy).unwrap(),
            layers,
            format,
        )
    }
}

#[test]
#[ignore = "set H3_TEXT, H3_TOKENIZER and H3_FIXTURES from tools.oracle.minimax_h3.conditioning"]
fn text_prefix_matches_transformers() {
    let policy = device();
    let _guard = policy.configure_cli().unwrap();
    let text = TextShards::open();
    let (g, layers, _) = text.graph(policy);
    let t = weights::tokenizer(
        &std::fs::read_to_string(std::env::var("H3_TOKENIZER").unwrap()).unwrap(),
    )
    .unwrap();
    let expected = presentation();
    let p =
        conditioning::present(&g, &t, &[], expected["prompt"].as_str().unwrap_or("A cat")).unwrap();
    assert_eq!(serde_json::json!(p.ids), expected["ids"]);
    assert_eq!(serde_json::json!(p.tags), expected["tags"]);
    let then = std::time::Instant::now();
    let actual = conditioning::encode(&g, &p, layers).unwrap();
    let name = format!("text.{layers}");
    eprintln!("text {:?}", then.elapsed());
    relative(&name, &actual, &fixture(&name), 0.005);
}

#[test]
#[ignore = "set H3_DIT and H3_FIXTURES from tools.oracle.minimax_h3.joint --prefix"]
fn dit_prefix_matches_diffusers() {
    let policy = device();
    let _guard = policy.configure_cli().unwrap();
    let gguf = crate::GGUFLoader::from_file(std::env::var("H3_DIT").unwrap()).unwrap();
    let (v, format) = weights::metadata(&gguf).unwrap();
    let mut plan = weights::schema(v);
    let prefix = format!("{}.", v.name());
    plan.retain(|name, _| {
        name.strip_prefix(&prefix).is_some_and(|k| {
            !k.starts_with("final_layer.")
                && (!k.starts_with("blocks.")
                    || k.starts_with("blocks.0.")
                    || k.starts_with("blocks.1."))
        })
    });
    let g = weights::Graph::load(
        &gguf,
        &plan,
        format,
        std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(8)),
        policy,
    )
    .unwrap();
    #[derive(serde::Deserialize)]
    struct Prefix {
        width: usize,
        height: usize,
        frames: usize,
        seed: u64,
    }
    let dir = std::path::PathBuf::from(std::env::var("H3_FIXTURES").unwrap());
    let Prefix {
        width,
        height,
        frames,
        seed,
    } = serde_json::from_slice(&std::fs::read(dir.join("prefix.json")).unwrap()).unwrap();
    let options = Options {
        width: Some(width),
        height: Some(height),
        frames,
        allow_short_video: true,
        seed,
        ..Options::default()
    };
    options.validate().unwrap();
    assert_eq!(options.aligned_frames(), frames);
    let text = fixture("text.3");
    let s = layout::Sequence::new(
        vec![1; text.len() / 5120],
        Grid {
            t: (frames - 5) / 17 * 5 + 2,
            h: height / 16,
            w: width / 16,
        },
        (frames * 5 + 1) / 3,
        vec![],
        seed,
        0.999,
    );
    relative(
        "positions",
        s.positions.as_flattened(),
        &fixture("positions"),
        1e-6,
    );
    assert_eq!(
        s.tags.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        fixture("tags")
    );
    relative("initial.video", &s.video, &fixture("initial.video"), 1e-6);
    relative("initial.audio", &s.audio, &fixture("initial.audio"), 1e-6);
    let then = std::time::Instant::now();
    let refined = transformer::refine(&g, v, &text).unwrap();
    relative("refined", &refined, &fixture("refined"), 0.005);
    let mut state = transformer::Step::new(&g, v, &s, &refined, [0.25, 0.75, 0.999]).unwrap();
    for i in 0..2 {
        state.block(&g, i).unwrap();
        let name = format!("block.{i}");
        relative(&name, &state.x, &fixture(&name), 0.005);
    }
    eprintln!("dit prefix {:?}", then.elapsed());
    #[cfg(feature = "vulkan")]
    crate::vulkan::ops::dump_linear_profile();
}

#[test]
fn validates_partition_specific_references_and_geometry() {
    use Kind::*;
    for refs in [&[][..], &[First], &[Last], &[First, Last]] {
        Variant::Fl2va.validate_kinds(refs).unwrap();
    }
    for refs in [&[First, First][..], &[Last, First], &[Audio], &[Image]] {
        assert!(Variant::Fl2va.validate_kinds(refs).is_err());
    }
    for refs in [
        &[][..],
        &[First],
        &[Audio],
        &[Image; 10],
        &[Video; 4],
        &[Image, Audio, Audio, Audio, Audio],
    ] {
        assert!(Variant::Ref2va.validate_kinds(refs).is_err());
    }
    Variant::Ref2va
        .validate_kinds(&[Audio, Image, Video])
        .unwrap();
    let mut options = Options::default();
    options.validate().unwrap();
    options.frames = 125;
    assert_eq!(options.aligned_frames(), 141);
    options.frames = 346;
    assert!(options.validate().is_err());
    options.frames = 0;
    assert!(options.validate().is_err());
    options.frames = 108;
    assert_eq!(options.aligned_frames(), 124);
    options.validate().unwrap();
    options.frames = 107;
    assert!(options.validate().is_err());
    options.frames = 22;
    assert!(options.validate().is_err());
    options.allow_short_video = true;
    options.width = Some(32);
    assert!(options.validate().is_err());
    options.height = Some(32);
    options.validate().unwrap();
    options.steps = 1;
    assert!(options.validate().is_err());
    options.steps = 2;
    for invalid in [f64::NAN, f64::MAX, f64::MIN_POSITIVE] {
        options.flow_shift = invalid;
        assert!(options.validate().is_err());
    }
}

#[test]
#[ignore = "set H3_VIDEO and H3_FIXTURES from tools.oracle.minimax_h3.components --component video"]
fn video_vae_matches_diffusers() {
    check_video_vae(
        32,
        &[(1, "video.encoded"), (22, "clip.encoded")],
        &[(7, "video"), (12, "overlap")],
    );
}

#[test]
#[ignore = "set H3_VIDEO and H3_FIXTURES from tools.oracle.minimax_h3.components --component tiles"]
fn spatial_tiles_match_diffusers() {
    check_video_vae(288, &[(1, "tiles.encoded")], &[(7, "tiles")]);
}

fn check_video_vae(size: usize, encode: &[(usize, &str)], decode: &[(usize, &str)]) {
    let latent = size / 16;
    let policy = device();
    let _guard = policy.configure_cli().unwrap();
    let gguf = crate::GGUFLoader::from_file(std::env::var("H3_VIDEO").unwrap()).unwrap();
    let mut plan = weights::schema(Variant::Fl2va);
    plan.retain(|name, _| name.starts_with("video."));
    let format = gguf
        .tensor_info("video.decoder.transformer_blocks.0.ff.w1.weight")
        .unwrap()
        .ggml_type;
    let g = weights::Graph::load(
        &gguf,
        &plan,
        format,
        std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(8)),
        policy,
    )
    .unwrap();
    for &(t, name) in encode {
        let frames = Frames {
            height: size,
            width: size,
            rgb: (0..t * size * size * 3).map(|i| (i % 251) as u8).collect(),
        };
        let then = std::time::Instant::now();
        let (z, shape) = video::encode(&g, &frames).unwrap();
        eprintln!("{name} {:?}", then.elapsed());
        #[cfg(feature = "vulkan")]
        crate::vulkan::ops::dump_linear_profile();
        assert_eq!(
            shape,
            Grid {
                t: if t == 1 { 1 } else { 7 },
                h: latent,
                w: latent
            }
        );
        relative(name, &z, &fixture(name), 0.005);
    }
    for &(t, name) in decode {
        let then = std::time::Instant::now();
        let out = video::decode(
            &g,
            &fixture(&format!("{name}.input")),
            Grid {
                t,
                h: latent,
                w: latent,
            },
        )
        .unwrap();
        eprintln!("{name}.decoded {:?}", then.elapsed());
        #[cfg(feature = "vulkan")]
        crate::vulkan::ops::dump_linear_profile();
        assert_eq!(
            out.grid().unwrap(),
            Grid {
                t: (t - 2) / 5 * 17 + 5,
                h: size,
                w: size
            }
        );
        let actual: Vec<_> = out.rgb.into_iter().map(|v| v as f32 / 255.).collect();
        let key = format!("{name}.decoded");
        let expected = fixture(&key);
        relative(&key, &actual, &expected, 0.02);
        let frame = size * size * 3;
        let worst = actual
            .chunks_exact(frame)
            .zip(expected.chunks_exact(frame))
            .map(|(a, b)| {
                let squared = a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                    .sum::<f64>();
                (squared / frame as f64).sqrt()
            })
            .fold(0., f64::max);
        eprintln!("{name}.worst_frame_rmse={worst:e}");
        assert!(worst <= 0.02, "{name} per-frame RGB RMSE {worst:e}");
    }
}

#[test]
#[ignore = "set H3_TEXT, H3_VISION, H3_TOKENIZER and the --with-image fixtures"]
fn image_conditioner_matches_transformers() {
    check_conditioner(false);
}

#[test]
#[ignore = "set H3_TEXT, H3_VISION, H3_TOKENIZER and the --mixed fixtures"]
fn mixed_conditioner_matches_transformers() {
    check_conditioner(true);
}

fn check_conditioner(mixed: bool) {
    let policy = device();
    let _guard = policy.configure_cli().unwrap();
    let text = TextShards::open();
    let (g, layers, format) = text.graph(policy);
    let vision = crate::GGUFLoader::from_file(std::env::var("H3_VISION").unwrap()).unwrap();
    let mut visual = weights::schema(Variant::Fl2va);
    visual.retain(|name, _| name.starts_with("vision."));
    let v = weights::Graph::load(&vision, &visual, format, g.pool.clone(), policy).unwrap();
    let t = weights::tokenizer(
        &std::fs::read_to_string(std::env::var("H3_TOKENIZER").unwrap()).unwrap(),
    )
    .unwrap();
    // Use the normalized picture from the oracle. A rectangular reference
    // changes the token count and the M-RoPE offset after vision_end.
    let dir = std::path::PathBuf::from(std::env::var("H3_FIXTURES").unwrap());
    let image = image::open(dir.join("reference.png")).unwrap().to_rgb8();
    let frame = Frames {
        height: image.height() as usize,
        width: image.width() as usize,
        rgb: image.into_raw(),
    };
    let reference = Reference {
        kind: Kind::Image,
        frames: Some(frame),
        pcm: vec![],
    };
    let mut refs = Vec::new();
    if mixed {
        refs.push(Reference {
            kind: Kind::Audio,
            frames: None,
            pcm: vec![0.; 2401 * 2],
        });
        let video = Frames {
            height: 32,
            width: 64,
            rgb: (0..25 * 32 * 64 * 3).map(|i| (i % 251) as u8).collect(),
        };
        refs.push(Reference {
            kind: Kind::Video,
            frames: Some(video),
            pcm: vec![0.; 1601 * 2],
        });
    }
    refs.push(reference);
    let expected = presentation();
    let prompt = expected["prompt"].as_str().unwrap();
    let p = conditioning::present(&v, &t, &refs, prompt).unwrap();
    assert_eq!(expected["ids"], serde_json::json!(p.ids));
    assert_eq!(expected["tags"], serde_json::json!(p.tags));
    let axes: Vec<_> = (0..3)
        .map(|axis| vec![p.positions.iter().map(|p| p[axis]).collect::<Vec<_>>()])
        .collect();
    assert_eq!(expected["positions"], serde_json::json!(axes));
    if mixed {
        let condition = |kind, shape: Option<Grid>, n: usize| layout::Condition {
            kind,
            video: shape.map(|z| (vec![0.; z.len() * 24], z)),
            audio: vec![0.; n * 64],
        };
        let conditions = vec![
            condition(Kind::Audio, None, 4),
            condition(Kind::Video, Some(Grid { t: 7, h: 2, w: 4 }), 3),
            condition(Kind::Image, Some(Grid { t: 1, h: 2, w: 2 }), 0),
        ];
        let seq = layout::Sequence::new(
            p.tags.clone(),
            Grid { t: 12, h: 4, w: 2 },
            65,
            conditions,
            42,
            0.999,
        );
        for (k, indices) in [
            ("tags", &seq.tags),
            ("audio_indices", &seq.audio_indices),
            ("video_indices", &seq.video_indices),
        ] {
            assert_eq!(
                indices.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                fixture(k),
                "{k}"
            );
        }
        relative(
            "mixed.positions",
            seq.positions.as_flattened(),
            &fixture("positions"),
            1e-6,
        );
    }
    let actual = conditioning::encode(&g, &p, layers).unwrap();
    let name = format!("text.{layers}");
    relative(&format!("image.{name}"), &actual, &fixture(&name), 0.005);
}

#[test]
fn reference_duration_budgets_apply_per_modality_after_trimming() {
    let mut opts = Options {
        frames: 345,
        ..Options::default()
    };
    let video = |frames: usize| Reference {
        kind: Kind::Video,
        frames: Some(Frames {
            width: 32,
            height: 32,
            rgb: vec![127; frames * 32 * 32 * 3],
        }),
        pcm: Vec::new(),
    };
    let audio = |seconds: usize| Reference {
        kind: Kind::Audio,
        frames: None,
        pcm: vec![0.; seconds * 32_000 * 2],
    };
    let mut refs = [video(8 * 24), video(7 * 24), audio(7), audio(8)];
    opts.validate_input(Variant::Ref2va, "camera", &refs)
        .unwrap();
    refs[0] = video(8 * 24 + 1);
    assert!(opts
        .validate_input(Variant::Ref2va, "camera", &refs)
        .is_err());
    refs[0] = video(8 * 24);
    refs[2] = audio(8);
    assert!(opts
        .validate_input(Variant::Ref2va, "camera", &refs)
        .is_err());
    opts.frames = 124;
    opts.validate_input(Variant::Ref2va, "camera", &refs)
        .unwrap();
}

#[test]
fn validates_media_before_accelerator_setup() {
    let opts = Options {
        frames: 22,
        allow_short_video: true,
        canvas_short_edge: 64,
        reference_image_short_edge: 32,
        ..Default::default()
    };
    let raw = |w, h, t| Frames {
        width: w,
        height: h,
        rgb: vec![127; w * h * t * 3],
    };
    let reference = |kind, f| Reference {
        kind,
        frames: Some(f),
        pcm: Vec::new(),
    };
    let mut refs = vec![
        reference(Kind::Image, raw(32, 32, 1)),
        reference(Kind::Video, raw(128, 64, 13)),
    ];
    opts.validate_input(Variant::Ref2va, "camera", &refs)
        .unwrap();
    assert!(opts
        .validate_input(Variant::Ref2va, "<|image_pad|>", &refs)
        .is_err());
    refs[0].frames = Some(raw(96, 16, 1));
    assert!(opts
        .validate_input(Variant::Ref2va, "camera", &refs)
        .unwrap_err()
        .contains("aspect"));
    refs.remove(0);
    refs[0].frames = Some(raw(32, 32, 12));
    assert!(opts
        .validate_input(Variant::Ref2va, "camera", &refs)
        .is_err());
    refs[0].kind = Kind::Image;
    assert!(opts
        .validate_input(Variant::Ref2va, "camera", &refs)
        .is_err());
    refs[0].frames = Some(raw(32, 32, 1));
    refs[0].pcm = vec![1., 0.];
    assert!(opts
        .validate_input(Variant::Ref2va, "camera", &refs)
        .is_err());
    refs.push(Reference {
        kind: Kind::Audio,
        frames: None,
        pcm: vec![1., f32::NAN],
    });
    refs[0].pcm.clear();
    assert!(opts
        .validate_input(Variant::Ref2va, "camera", &refs)
        .is_err());
}

#[test]
#[ignore = "set H3_FIXTURES from tools.oracle.minimax_h3.conditioning --component resize"]
fn nonuniform_rgb_resizing_matches_image_processors() {
    let source = || Frames {
        height: 32,
        width: 64,
        rgb: (0..32 * 64 * 3).map(|i| (i % 251) as u8).collect(),
    };
    for (name, cover) in [("resize.anchor", false), ("resize.follower", true)] {
        let mut frames = source();
        pipeline::resize(&mut frames, 96, 64, cover).unwrap();
        let actual: Vec<_> = frames.rgb.into_iter().map(|v| v as f32 / 255.).collect();
        relative(name, &actual, &fixture(name), 0.005);
    }
    let (tokens, h, w) = vision::patches(&source(), [0, 0], 1).unwrap();
    assert_eq!((h, w), (12, 24));
    relative("resize.patches", &tokens, &fixture("resize.patches"), 0.005);
}

#[test]
fn vision_normalization_preserves_near_gray_contrast() {
    // Qwen2VLImageProcessorFast normalizes in the original byte range.
    // Near the mid-point, subtracting 1 after scaling loses significant digits.
    let rgb = [127, 128, 129];
    let image = Frames {
        width: 256,
        height: 256,
        rgb: rgb.repeat(256 * 256),
    };
    let (patches, h, w) = vision::patches(&image, [0, 0], 1).unwrap();
    assert_eq!((h, w), (16, 16));
    assert_eq!(patches.len(), h * w * 3 * 512);
    for (v, &level) in patches.as_chunks::<512>().0.iter().zip(rgb.iter().cycle()) {
        let reference = (f64::from(level) - 127.5) / 127.5;
        let peak = v
            .iter()
            .map(|&x| (f64::from(x) - reference).abs())
            .fold(0.0, f64::max);
        assert!(peak < 1e-7 * reference.abs(), "level {level}, peak {peak}");
    }
}

#[test]
fn reference_canvas_and_vision_use_different_rgb_filters() {
    use super::resample::Filter;

    // 7x4 ramp with wrap-around edges. Downsample to 5x3 with Pillow Lanczos
    // and torch.nn.functional.interpolate (uint8, bicubic, antialias).
    let source: Vec<u8> = (0..7 * 4 * 3).map(|i| i % 8 * 31).collect();
    let cases: [(Filter, [u8; 45]); 2] = [
        (
            Filter::Lanczos,
            [
                38, 66, 117, 129, 156, 72, 90, 139, 73, 138, 81, 138, 147, 46, 71, 105, 147, 176,
                45, 76, 124, 133, 161, 62, 84, 132, 85, 146, 82, 134, 149, 45, 76, 101, 144, 174,
                41, 70, 121, 143, 170, 57, 70, 120, 89,
            ],
        ),
        (
            Filter::Cubic,
            [
                43, 74, 115, 125, 156, 76, 91, 131, 75, 140, 87, 130, 139, 52, 82, 101, 139, 169,
                52, 82, 121, 126, 157, 69, 89, 129, 85, 145, 85, 126, 149, 48, 79, 100, 139, 171,
                47, 78, 113, 137, 167, 66, 77, 118, 89,
            ],
        ),
    ];
    for (filter, reference) in cases {
        let actual = filter.resize(&source, (7, 4), (5, 3)).unwrap();
        assert_eq!(actual.len(), reference.len());
        let mse = actual
            .iter()
            .zip(reference)
            .map(|(&a, b)| (f32::from(a) - f32::from(b)).powi(2))
            .sum::<f32>()
            / actual.len() as f32;
        assert!(mse.sqrt() <= 0.5, "RGB RMSE {}", mse.sqrt());
        assert!(filter.resize(&source, (7, 4), (usize::MAX, 1)).is_err());
    }
}
