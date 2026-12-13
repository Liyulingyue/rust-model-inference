use super::*;
use std::path::PathBuf;

#[test]
fn rejects_invalid_inputs() {
    for bad in [
        "",
        "\u{3000}",
        "<|speaker:00|>hi",
        "<|speaker:16|>",
        "ok<|speakerX",
        "<|voice|>",
        "<|semantic:2|>",
        "<|im_start|>",
    ] {
        assert!(validate_text(bad).is_err(), "{bad:?}");
    }
    assert!(validate_text(" \t<|speaker:15|>你好。\n<|speaker:0|>Hi").is_ok());
    for options in [
        Options {
            max_frames: 0,
            ..Default::default()
        },
        Options {
            temperature: f32::NAN,
            ..Default::default()
        },
        Options {
            top_p: 0.,
            ..Default::default()
        },
        Options {
            top_k: 0,
            ..Default::default()
        },
    ] {
        assert!(options.validate().is_err());
    }
}

#[test]
fn fp8_values_and_scale_axes() {
    use weights::*;
    for (bits, expected) in [
        (0, 0.),
        (1, 1. / 512.),
        (0x38, 1.),
        (0x7e, 448.),
        (0xfe, -448.),
    ] {
        assert_eq!(e4m3(bits), expected);
    }
    assert!(e4m3(127).is_nan());
    assert!(e4m3(255).is_nan());
    let scales = [1f32, 2., 3., 4.];
    let x = [1f32; 256];
    let row = [0x38; 256];
    assert_eq!(fp8_dot(&x, &row, &scales[..2]), 384.);
    assert_eq!(fp8_dot(&x, &row, &scales[2..]), 896.);
}

fn compare(out: &[f32], expected: &serde_json::Value, label: &str) {
    let expected: Vec<f32> = serde_json::from_value(expected.clone()).unwrap();
    assert_eq!(out.len(), expected.len());
    let mut abs = 0f32;
    let mut sq = 0f64;
    for (&a, b) in out.iter().zip(expected) {
        assert!(a.is_finite());
        abs = abs.max((a - b).abs());
        sq += ((a - b) as f64).powi(2);
    }
    let rmse = (sq / out.len() as f64).sqrt();
    eprintln!("{label} max_abs={abs:e} rmse={rmse:e}");
    assert!(abs <= 5e-4 && rmse <= 5e-5);
}

#[test]
#[ignore = "requires tools/oracle/drama3/fixture.py output"]
fn official_tiny() {
    let dir = PathBuf::from("target/drama3/tiny");
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let model = Generator::load(&dir).unwrap();
    let opts = Options {
        temperature: 0.,
        top_k: 1,
        max_frames: 2,
        seed: 42,
        ..Default::default()
    };
    let ids = model.prompt("你好。", None).unwrap();
    assert_eq!(
        serde_json::json!(ids.iter().map(|f| f.token).collect::<Vec<_>>()),
        expected["input_ids"]
    );
    let mut n = 0;
    let mut k = 0;
    let result = model
        .generate(
            &ids,
            &opts,
            |h, l| {
                compare(h, &expected["hidden"][n], &format!("hidden {n}"));
                compare(l, &expected["logits"][n], &format!("logits {n}"));
                n += 1;
            },
            |i, l| {
                compare(
                    l,
                    &expected["residual_logits"][k / 9][i],
                    &format!("residual {k}"),
                );
                k += 1;
            },
        )
        .unwrap();
    assert_eq!(k, 18);
    assert_eq!(n, 2);
    assert_eq!(serde_json::json!(result), expected["frames"]);
}

#[test]
#[ignore = "requires fixture.py output, including the reference prompt"]
fn reference_prompt() {
    let dir = PathBuf::from("target/drama3/tiny");
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let codes: Vec<[u32; 10]> = serde_json::from_value(expected["frames"].clone()).unwrap();
    let model = Generator::load(&dir).unwrap();
    let rows = model
        .prompt(
            "  <|speaker:2|>测试。",
            Some((" \t<|speaker:2|>你好。", &codes)),
        )
        .unwrap();
    let actual: Vec<Vec<u32>> = rows
        .iter()
        .map(|f| {
            std::iter::once(f.token)
                .chain(f.codes.unwrap_or_default())
                .collect()
        })
        .collect();
    assert_eq!(serde_json::json!(actual), expected["reference_prompt"]);
}

#[test]
#[ignore = "requires real weights and stream_oracle.py output"]
fn real_two_frames() {
    check_generation("target/drama3/real.json", 2);
}

#[test]
#[ignore = "requires real weights and stream_oracle.py --frames 48"]
fn short_speech() {
    check_generation("target/drama3/speech.json", 48);
}

fn check_generation(path: &str, budget: usize) {
    // Real BF16 weights can produce large outliers. Use a per-vector
    // relative L2 tolerance (1e-3); greedy codes are compared exactly.
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = Generator::load(std::path::Path::new("models/drama-3")).unwrap();
    let ids = model.prompt("你好。", None).unwrap();
    assert_eq!(
        serde_json::json!(ids.iter().map(|r| r.token).collect::<Vec<_>>()),
        expected["input_ids"]
    );
    let opts = Options {
        temperature: 0.,
        top_k: 1,
        max_frames: budget,
        seed: 42,
        ..Default::default()
    };
    let mut n = 0;
    let mut k = 0;
    let mut max_main = 0f64;
    let mut max_residual = 0f64;
    let metrics = |x: &[f32], y: &serde_json::Value, label: &str| {
        let target: Vec<f32> = serde_json::from_value(y.clone()).unwrap();
        assert_eq!(target.len(), x.len());
        let mut sq = 0f64;
        let mut denom = 0f64;
        let mut max = 0f64;
        for (a, b) in x.iter().zip(target) {
            let diff = (f64::from(*a) - f64::from(b)).abs();
            max = max.max(diff);
            sq += diff * diff;
            denom += f64::from(b).powi(2);
        }
        let relative = (sq / denom.max(1e-30)).sqrt();
        assert!(relative.is_finite());
        eprintln!(
            "{label} max_abs={max:e} rmse={:e} relative={relative:e}",
            (sq / x.len() as f64).sqrt()
        );
        relative
    };
    let frames = model
        .generate(
            &ids,
            &opts,
            |h, l| {
                max_main = max_main.max(metrics(h, &expected["hidden"][n], &format!("hidden {n}")));
                max_main = max_main.max(metrics(l, &expected["logits"][n], &format!("logits {n}")));
                n += 1;
            },
            |i, l| {
                max_residual = max_residual.max(metrics(
                    l,
                    &expected["residual_logits"][k / 9][i],
                    &format!("residual {k}"),
                ));
                k += 1;
            },
        )
        .unwrap();
    eprintln!("real frames={frames:?} max_main={max_main:e} max_residual={max_residual:e}");
    assert_eq!(expected["max_frames"], budget);
    let reason = if frames.len() < budget {
        "eos"
    } else {
        "length"
    };
    assert_eq!(expected["finish_reason"], reason);
    assert_eq!(n, frames.len() + usize::from(reason == "eos"));
    assert_eq!(k, frames.len() * 9);
    assert_eq!(expected["hidden"].as_array().unwrap().len(), n);
    assert_eq!(
        expected["residual_logits"].as_array().unwrap().len(),
        frames.len()
    );
    assert_eq!(serde_json::json!(frames), expected["frames"]);
    assert!(max_main <= 1e-3 && max_residual <= 1e-3);
}

#[test]
#[ignore = "requires the converter output directories target/drama3/tiny-{type}"]
fn converted_tiny() {
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read("target/drama3/tiny/expected.json").unwrap())
            .unwrap();
    let opts = Options {
        temperature: 0.,
        top_k: 1,
        max_frames: 2,
        seed: 42,
        ..Default::default()
    };
    for fmt in [
        "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k",
    ] {
        let dir = PathBuf::from(format!("target/drama3/tiny-{fmt}"));
        let model = Generator::load(&dir).unwrap();
        let ids = model.prompt("你好。", None).unwrap();
        let mut i = 0;
        let mut relative = 0f32;
        let result = model
            .generate(
                &ids,
                &opts,
                |h, l| {
                    if i == 0 {
                        let reference: Vec<f32> =
                            serde_json::from_value(oracle["logits"][0].clone()).unwrap();
                        let sq = reference
                            .iter()
                            .zip(l)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f32>();
                        relative = (sq / reference.iter().map(|a| a * a).sum::<f32>()).sqrt();
                        if fmt == "f32" {
                            compare(h, &oracle["hidden"][0], "GGUF F32 hidden");
                        }
                    }
                    i += 1;
                },
                |_, _| {},
            )
            .unwrap();
        eprintln!("converted {fmt}: first_logits rel_l2={relative:e} frames={result:?}");
        assert_eq!(result.len(), 2);
        assert!(relative.is_finite());
        if fmt == "f32" {
            assert_eq!(serde_json::json!(result), oracle["frames"]);
        }
    }
}

#[test]
#[ignore = "requires compare_gguf.py and tiny GGUF directories"]
fn same_weight_gguf_projections() {
    #[derive(serde::Deserialize)]
    struct Probe {
        mode: String,
        name: String,
        input: Vec<f32>,
        expected: Vec<f32>,
        max_abs_limit: f64,
        rel_l2_limit: f64,
    }
    let probes: Vec<Probe> =
        serde_json::from_slice(&std::fs::read("target/drama3/gguf-probes.json").unwrap()).unwrap();
    assert_eq!(probes.len(), 27);
    for mode in [
        "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k",
    ] {
        let dir = PathBuf::from(format!("target/drama3/tiny-{mode}"));
        let config = Config::load(&dir).unwrap();
        let weights = Weights::open(&dir, &config).unwrap();
        let mut count = 0;
        for probe in probes.iter().filter(|p| p.mode == mode) {
            count += 1;
            let actual = weights.linear(&probe.name, &probe.input);
            assert_eq!(actual.len(), probe.expected.len());
            let mut maximum = 0f64;
            let mut sq = 0f64;
            let mut denom = 0f64;
            for (value, &reference) in actual.iter().zip(&probe.expected) {
                let delta = f64::from(*value) - f64::from(reference);
                maximum = maximum.max(delta.abs());
                sq += delta * delta;
                denom += f64::from(reference).powi(2);
            }
            let relative = (sq / denom).sqrt();
            eprintln!(
                "{mode} {} max_abs={maximum:e} rel_l2={relative:e}",
                probe.name
            );
            assert!(maximum <= probe.max_abs_limit && relative <= probe.rel_l2_limit);
        }
        assert_eq!(count, 3);
    }
}

#[test]
fn seeded_sampling_obeys_legal_band() {
    let opts = Options {
        temperature: 0.8,
        top_k: 4,
        top_p: 1.,
        ..Options::default()
    };
    let draw = || {
        let mut rng = StdRng::seed_from_u64(opts.seed);
        (0..32)
            .map(|_| tower::sample(&[0.3, 0.1, 0.5, 0.6], 2, &opts, &mut rng).unwrap())
            .collect::<Vec<_>>()
    };
    let values = draw();
    assert_eq!(values, draw());
    assert!(values.iter().all(|&v| v < 2));
    assert!(values.contains(&0) && values.contains(&1));
    let mut rng = StdRng::seed_from_u64(42);
    assert!(tower::sample(&[f32::NAN], 1, &opts, &mut rng).is_err());
    let greedy = Options {
        temperature: 0.,
        ..opts
    };
    assert_eq!(
        tower::sample(&[1., 1., 4.], 2, &greedy, &mut rng).unwrap(),
        0
    );
}

#[test]
#[ignore = "requires fixture.py or local model config"]
fn reject_incompatible_configs() {
    use serde_json::{json, Value};
    let base: Value =
        serde_json::from_slice(&std::fs::read("target/drama3/tiny/config.json").unwrap()).unwrap();
    Config::parse(base.clone()).unwrap();
    for (pointer, bad, reason) in [
        (
            "/quantization_config/weight_block_size",
            json!([64, 128]),
            "quantization_config",
        ),
        ("/audio_decoder_config/num_codebooks", json!(9), "codebooks"),
        (
            "/text_config/layer_types/0",
            json!("sliding_attention"),
            "layer_types",
        ),
        (
            "/text_config/num_experts_per_tok",
            json!(4),
            "expert geometry",
        ),
        (
            "/text_config/linear_num_key_heads",
            json!(0),
            "linear_attention geometry",
        ),
        ("/audio_decoder_config/n_local_heads", json!(0), "GQA"),
        ("/semantic_start_token_id", json!(u64::MAX), "semantic band"),
    ] {
        let mut v = base.clone();
        *v.pointer_mut(pointer).unwrap() = bad;
        let error = Config::parse(v).err().unwrap();
        assert!(error.contains(reason), "{error}");
    }
    let mut huge = base;
    huge["text_config"]["linear_num_value_heads"] = json!(256);
    huge["text_config"]["linear_value_head_dim"] = json!(1024);
    huge["text_config"]["linear_key_head_dim"] = json!(1024);
    assert!(Config::parse(huge)
        .err()
        .unwrap()
        .contains("GDN state size"));
}

/// Check every expert decision independently of sampling. The second pass
/// receives the oracle's first code row and the Rust prefill state.
#[test]
#[ignore = "requires complete weights and stream_oracle.py --trace"]
fn real_routing() {
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read("target/drama3/real.json").unwrap()).unwrap();
    let model = Generator::load(Path::new("models/drama-3")).unwrap();
    let (w, c) = (&model.weights, &model.config);
    let prompt = model.prompt("你好。", None).unwrap();
    let codes: [u32; 10] = serde_json::from_value(expected["frames"][0].clone()).unwrap();
    let first = Frame {
        token: c.semantic_start_token_id as u32 + codes[0],
        codes: Some(codes),
    };
    let layers = expected["trace"]["layers"].as_array().unwrap();
    let depth = c.text_config.num_hidden_layers;
    assert_eq!(layers.len(), depth * 2);
    let mut backbone = Backbone::new(c);
    let mut decisions = 0;
    let mut mismatches = 0;
    let mut set_mismatches = 0;
    let mut worst = 0f64;
    for (pass, frames, start) in [
        (0, prompt.as_slice(), 0),
        (1, std::slice::from_ref(&first), prompt.len()),
    ] {
        let mut rows: Vec<_> = frames.iter().map(|f| tower::embed(w, f)).collect();
        backbone.run_layers(w, c, &mut rows, start, |layer, pos, x, route| {
            let want = &layers[pass * depth + layer];
            let row = pos - start;
            assert_eq!(want["layer"], layer);
            let mut ids: Vec<usize> = serde_json::from_value(want["experts"][row].clone()).unwrap();
            let mut got: Vec<_> = route.iter().map(|r| r.0).collect();
            assert_eq!(ids.len(), c.text_config.num_experts_per_tok);
            assert_eq!(ids.len(), got.len());
            decisions += ids.len();
            if got != ids {
                if mismatches < 4 {
                    eprintln!(
                        "routing layer={layer} pos={pos} got={got:?} expected={ids:?} margin={}",
                        want["margin"][row]
                    );
                }
                mismatches += 1;
                ids.sort_unstable();
                got.sort_unstable();
                set_mismatches += usize::from(ids != got);
            }
            if row + 1 == frames.len() {
                let target = if layer == 0 {
                    &want["hidden"][row]
                } else {
                    &want["last_hidden"]
                };
                let h: Vec<f32> = serde_json::from_value(target.clone()).unwrap();
                assert_eq!(x.len(), h.len());
                let sq: f64 = x
                    .iter()
                    .zip(&h)
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum();
                let denom: f64 = h.iter().map(|&v| f64::from(v).powi(2)).sum();
                let rel = (sq / denom.max(1e-30)).sqrt();
                assert!(rel.is_finite());
                if rel > 1e-3 {
                    eprintln!("layer={layer} pos={pos} hidden rel_l2={rel:e}");
                }
                worst = worst.max(rel);
            }
        });
    }
    eprintln!("route decisions={decisions} changed rows={mismatches} changed sets={set_mismatches} worst hidden rel_l2={worst:e}");
    assert_eq!(
        decisions,
        (prompt.len() + 1) * depth * c.text_config.num_experts_per_tok
    );
    assert_eq!(mismatches, 0);
    assert!(worst <= 1e-3);
}
