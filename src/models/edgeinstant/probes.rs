use super::{codec::Codec, net::Net, talker::Talker};
use crate::{
    core::thread_pool::ComputePool,
    format::ggufrs::{open_model_source, ComponentRole},
};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(std::env::var_os("EDGEINSTANT_REFERENCE").unwrap())
}
fn read(key: &str) -> Vec<f32> {
    let bytes = std::fs::read(root().join(format!("{key}.f32"))).unwrap();
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}
fn compare(key: &str, actual: &[f32], limit: f64) {
    let target = read(key);
    assert_eq!(target.len(), actual.len());
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum::<f64>()
    };
    let d: Vec<_> = target.iter().zip(actual).map(|(a, b)| a - b).collect();
    let relative = (dot(&d, &d) / dot(&target, &target)).sqrt();
    let cosine = dot(&target, actual) / (dot(&target, &target) * dot(actual, actual)).sqrt();
    eprintln!("{key}: rel_l2={relative:.8} cosine={cosine:.10}");
    assert!(relative < limit && cosine > 0.999);
}
#[cfg(feature = "vulkan")]
fn probe_device() -> Option<std::cell::RefCell<super::device::Graph>> {
    std::env::var_os("EDGEINSTANT_PROBE_GPU").map(|_| {
        std::cell::RefCell::new(
            super::device::Graph::new(crate::compute::ComputePolicy::Vulkan, true).unwrap(),
        )
    })
}

#[test]
#[ignore = "requires the pinned EdgeInstant voice GGUF and voice_reference.py output"]
fn voice_against_reference() {
    let path = PathBuf::from(std::env::var_os("EDGEINSTANT_VOICE").unwrap());
    let s = open_model_source(&path, ComponentRole::Llm).unwrap();
    let pool = ComputePool::new(4);
    #[cfg(feature = "vulkan")]
    let device = probe_device();
    let net = Net {
        s: s.as_ref(),
        pool: &pool,
        #[cfg(feature = "vulkan")]
        device: device.as_ref(),
    };
    let feature = read("text");
    let (_, scores) = Talker::new(42, true).logits(net, Some(&feature)).unwrap();
    compare("talker", &scores, 0.005);
    let codes = Talker::new(42, true)
        .advance(net, Some(&feature))
        .unwrap()
        .unwrap();
    eprintln!("greedy codes {codes:?}");
    let expected: [usize; 16] =
        serde_json::from_slice(&std::fs::read(root().join("codes.json")).unwrap()).unwrap();
    assert_eq!(codes, expected);
    let frames: Vec<[usize; 16]> =
        serde_json::from_slice(&std::fs::read(root().join("frames.json")).unwrap()).unwrap();
    let mut codec = Codec::new();
    let now = std::time::Instant::now();
    let mut pcm = Vec::new();
    for frame in frames {
        pcm.extend(codec.decode(net, &frame).unwrap());
    }
    eprintln!("codec {:?}", now.elapsed());
    compare("pcm", &pcm, 0.02);
    compare("pcm_stream", &pcm, 0.02);
}

#[test]
#[ignore = "requires the pinned EdgeInstant voice GGUF and voice_reference.py output"]
fn duplex_against_reference() {
    let path = PathBuf::from(std::env::var_os("EDGEINSTANT_VOICE").unwrap());
    let s = open_model_source(&path, ComponentRole::Llm).unwrap();
    let pool = ComputePool::new(4);
    #[cfg(feature = "vulkan")]
    let device = probe_device();
    let net = Net {
        s: s.as_ref(),
        pool: &pool,
        #[cfg(feature = "vulkan")]
        device: device.as_ref(),
    };
    for i in 0..2 {
        let probs = super::state::acoustic(net, &read("state_input"), i == 1, 4).unwrap();
        let actions =
            super::state::decision(net, &read("decision_input"), &probs, i == 1, 3, 4).unwrap();
        for (name, actual) in [
            ("state", probs.as_slice()),
            ("decision", actions.as_slice()),
        ] {
            let expected = read(&format!("{name}{i}"));
            assert_eq!(actual.len(), expected.len());
            let delta = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("{name}{i} max_abs={delta:.9}");
            assert!(delta <= 0.002);
        }
    }
}

#[test]
#[ignore = "requires BF16 Thinker, projector, voice and live_reference.py output"]
fn acoustic_window_and_turn_against_reference() {
    #[cfg(feature = "parity-trace")]
    let _trace = super::outer_trace_scope();
    use super::duplex::{Action, Reading, Turn};
    use crate::{
        app::text::RuntimeOptions,
        compute::ComputePolicy,
        core::{scratchpad::KvFormat, tensor::TensorSource, tokenizer::BPETokenizer},
    };
    use std::sync::Arc;
    let path = |key: &str| PathBuf::from(std::env::var_os(key).unwrap());
    let source: Arc<dyn TensorSource> =
        open_model_source(&path("EDGEINSTANT_GGUF"), ComponentRole::Llm)
            .unwrap()
            .into();
    let projector: Arc<dyn TensorSource> =
        open_model_source(&path("EDGEINSTANT_MMPROJ"), ComponentRole::Mmproj)
            .unwrap()
            .into();
    let tokenizer =
        Arc::new(BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap());
    let opts = RuntimeOptions::from_model(source, Arc::new(ComputePool::new(4)), tokenizer)
        .with_mmproj(Some(projector))
        .with_max_context(512);
    let t = std::time::Instant::now();
    let vectors =
        super::audio::state_vectors(opts.mmproj.as_deref().unwrap(), &read("window"), &opts.pool)
            .unwrap();
    compare("state_audio", &vectors, 0.005);
    eprintln!("acoustic tower {:?}", t.elapsed());
    let mut targets = vec![ComputePolicy::Cpu];
    if std::env::var_os("EDGEINSTANT_GPU").is_some() {
        targets.extend([ComputePolicy::Auto, ComputePolicy::Vulkan]);
    }
    if std::env::var_os("EDGEINSTANT_PROBE_GPU").is_some() {
        targets.retain(|t| *t != ComputePolicy::Cpu);
        assert!(
            !targets.is_empty(),
            "also set EDGEINSTANT_GPU for live GPU tests"
        );
    }
    for target in targets {
        for kv in [KvFormat::F16, KvFormat::F32] {
            let opts = opts.clone().with_compute(target).with_kv_format(kv);
            let voice = super::Voice::new(
                opts,
                open_model_source(&path("EDGEINSTANT_VOICE"), ComponentRole::Llm)
                    .unwrap()
                    .into(),
            )
            .unwrap();
            let mut model = voice.prefix_model(8).unwrap();
            let mut session = crate::models::qwen35::trunk::HybridSession::new_for_features(
                &mut model,
                52,
                52,
                voice.opts.pool.clone(),
                target,
                kv,
            )
            .unwrap();
            let audio = voice
                .encode_wave(voice.opts.mmproj.as_deref().unwrap(), &read("window"), 48)
                .unwrap();
            compare("state_audio", &audio, 0.005);
            let now = std::time::Instant::now();
            let scores = voice
                .read_state(&mut session, &read("window"), false, 0, None)
                .unwrap();
            eprintln!(
                "{target:?} {kv:?} microphone {:?} {scores:?}",
                now.elapsed()
            );
            let silence = vec![0.; 24 * 2560];
            voice
                .read_state(&mut session, &silence, true, 3, None)
                .unwrap();
            let again = voice
                .read_state(&mut session, &read("window"), false, 0, None)
                .unwrap();
            assert!(scores
                .iter()
                .zip(again)
                .all(|(a, b)| (*a - b).abs() < 0.0001));
            let reading = Reading {
                scores,
                silence: 3,
                since: 50,
                playing: false,
                frame: 0,
            };
            drop(session);
            let turn = Turn::new(&[], &read("turn"), 3);
            let start = std::time::Instant::now();
            let (action, p) = voice.candidate(&turn, reading).unwrap();
            eprintln!("candidate cold {:?}", start.elapsed());
            if target != ComputePolicy::Cpu {
                for _ in 0..3 {
                    let start = std::time::Instant::now();
                    let (again, q) = voice.candidate(&turn, reading).unwrap();
                    eprintln!("candidate resident {:?}", start.elapsed());
                    assert_eq!(again, action);
                    assert!(q.iter().zip(p).all(|(a, b)| (*a - b).abs() < 0.0001));
                }
            }
            eprintln!("{target:?} {kv:?} decision {action:?} {p:?}");
            for (name, row) in [("microphone", scores.as_slice()), ("action", p.as_slice())] {
                let expected = read(name);
                assert_eq!(row.len(), expected.len());
                let delta = row
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                eprintln!("{name}: max_abs={delta:.7}");
                assert!(delta < 0.02);
            }
            assert_eq!(action, Action::Listen);
        }
    }
}

#[test]
#[ignore = "requires the release Talker and the forced text features from live_reference.py"]
fn forced_utterance_including_eos_and_playback_offsets() {
    let path = PathBuf::from(std::env::var_os("EDGEINSTANT_VOICE").unwrap());
    let s = open_model_source(&path, ComponentRole::Llm).unwrap();
    let pool = ComputePool::new(4);
    #[cfg(feature = "vulkan")]
    let device = probe_device();
    let net = Net {
        s: s.as_ref(),
        pool: &pool,
        #[cfg(feature = "vulkan")]
        device: device.as_ref(),
    };
    // Reuse the same weights and storage after EOS. Every new invocation
    // must reset the causal convolution taps and the three KV histories.
    for _ in 0..3 {
        check_utterance(net);
    }
}

fn check_utterance(net: Net<'_>) {
    let mut talker = Talker::new(42, true);
    let mut codec = Codec::new();
    let text = read("conditioning");
    let mut features = text.chunks_exact(6144);
    let expected: Vec<([usize; 16], usize)> =
        serde_json::from_slice(&std::fs::read(root().join("utterance.json")).unwrap()).unwrap();
    let mut pcm = Vec::new();
    let start = std::time::Instant::now();
    for (ids, completed) in &expected {
        let next = if talker.needs_text() {
            features.next()
        } else {
            None
        };
        let codes = talker.advance(net, next).unwrap().unwrap();
        assert_eq!(&codes, ids);
        assert_eq!(talker.completed, *completed);
        pcm.extend(codec.decode(net, &codes).unwrap());
    }
    assert!(features.next().is_none());
    assert!(talker.advance(net, None).unwrap().is_none());
    eprintln!("utterance time {:?}", start.elapsed());
    compare("utterance", &pcm, 0.02);
}
