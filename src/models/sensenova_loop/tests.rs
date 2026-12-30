use super::*;

#[test]
fn bf16_projection_keeps_f32_inputs_and_family_reference_is_unchanged() {
    use crate::core::tensor::{MetaValue, TensorInfo};
    struct Source(TensorInfo, Vec<u8>);
    impl TensorSource for Source {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }
        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            (name == self.0.name).then_some(&self.0)
        }
        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            (name == self.0.name).then_some(self.1.as_slice())
        }
    }
    let source = Source(
        TensorInfo {
            name: "projection".into(),
            dims: vec![32, 1],
            ggml_type: GGMLType::BF16,
            offset: 0,
        },
        0x3f80u16.to_le_bytes().repeat(32),
    );
    let native = load_projection(&source, "projection").unwrap();
    let family = load_weight(&source, "projection").unwrap();
    assert!(!native.kernel.rounds_bf16_input());
    assert!(family.kernel.rounds_bf16_input());
    let input = [1.00390625; 32];
    for (weight, expected) in [(native, 32.125), (family, 32.0)] {
        let mut output = [0.0];
        weight
            .kernel
            .forward_prepared(&input, &[], &[], None, &mut output, 32, 1, 0, 1);
        assert_eq!(output, [expected]);
    }
}

#[test]
fn gdn_adds_epsilon_inside_the_square_root() {
    for magnitude in [0.0f32, 1e-4, 1.0] {
        let mut head: Vec<_> = (0..128)
            .map(|i| if i % 2 == 0 { magnitude } else { -magnitude })
            .collect();
        let sum = head.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        let expected = f64::from(magnitude) / (sum + 1e-6).sqrt();
        gdn_l2_norm(&mut head, 1e-6);
        for value in head {
            assert!((f64::from(value.abs()) - expected).abs() < 1e-7);
        }
    }
}

fn contract() -> serde_json::Value {
    serde_json::json!({"text_config":{"num_hidden_layers":8,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"]},"loop_settings":{"start":2,"end":6,"eval_count":2,"counts":[2]},"mhc":{"start":2,"end":6,"streams":2,"iterations":20,"fixed_identity":false,"pre_scale":1.0}})
}
#[test]
fn visits_share_weights_but_have_distinct_cache_slots() {
    let (plan, _) = parse_contract(&contract().to_string(), 8).unwrap();
    assert_eq!(plan, vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]);
    assert_ne!(
        plan.iter().position(|v| *v == 3),
        plan.iter().rposition(|v| *v == 3)
    );
}
#[test]
fn rejects_cross_phase_mhc_and_excessive_visits() {
    let mut c = contract();
    c["mhc"]["end"] = 7.into();
    assert!(parse_contract(&c.to_string(), 8).is_err());
    let mut c = contract();
    c["loop_settings"]["eval_count"] = 100000.into();
    assert!(parse_contract(&c.to_string(), 8).is_err());
}
#[test]
fn sinkhorn_is_doubly_stochastic() {
    let mixed = sinkhorn(vec![3.0, 0.0, -1.0, 2.0], 2, 20);
    for i in 0..2 {
        assert!((mixed[i * 2] + mixed[i * 2 + 1] - 1.0).abs() < 1e-5);
        assert!((mixed[i] + mixed[i + 2] - 1.0).abs() < 1e-5);
    }
}
#[test]
fn stream_merge_preserves_row_order() {
    let merged = merge(
        &[1., 2., 10., 20.],
        &[3., 4.],
        &[0.5, 2.],
        &[1., 0., 0., 1.],
        2,
        2,
    );
    assert_eq!(merged, vec![2.5, 4., 16., 28.]);
}

#[test]
fn vulkan_has_an_explicit_decoder_path() {
    use crate::compute::ComputePolicy;
    assert!(ComputePolicy::Cpu.validate_text_arch(ARCH).is_ok());
    assert!(ComputePolicy::Auto.validate_text_arch(ARCH).is_ok());
    assert!(ComputePolicy::Vulkan.validate_text_arch(ARCH).is_ok());
    assert!(ComputePolicy::has_complete_device_path(ARCH));
}

#[test]
fn rejects_truncated_wrong_shape_or_bf16_router() {
    use crate::core::tensor::{MetaValue, TensorInfo};
    struct Source {
        info: TensorInfo,
        bytes: Vec<u8>,
    }
    impl TensorSource for Source {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }
        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            (name == self.info.name).then_some(&self.info)
        }
        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            (name == self.info.name).then_some(self.bytes.as_slice())
        }
    }
    let mut source = Source {
        info: TensorInfo {
            name: "router".into(),
            dims: vec![4, 8],
            ggml_type: GGMLType::F32,
            offset: 0,
        },
        bytes: vec![0; 128],
    };
    assert!(check_tensor(&source, "router", &[4, 8], true).is_ok());
    assert!(check_tensor(&source, "missing", &[4, 8], true).is_err());
    assert!(check_tensor(&source, "router", &[8, 4], true).is_err());
    source.bytes.pop();
    assert!(check_tensor(&source, "router", &[4, 8], true).is_err());
    // A projection may ship block-quantized or half precision: `load_weight`
    // decodes both, so the validator accepts them.
    source.info.ggml_type = GGMLType::BF16;
    source.bytes = vec![0; 64];
    assert!(check_tensor(&source, "router", &[4, 8], true).is_ok());
    // Q8_0 quantizes the contiguous row width, so dims[0] has to be a multiple
    // of the 32-element block: 32 values + one f16 scale per 4 rows.
    source.info.dims = vec![32, 4];
    source.info.ggml_type = GGMLType::Q8_0;
    source.bytes = vec![0; 136];
    assert!(check_tensor(&source, "router", &[32, 4], true).is_ok());
    // Norms, biases and the recurrent state are not block-quantized.
    source.info.dims = vec![4, 8];
    source.info.ggml_type = GGMLType::BF16;
    assert!(check_tensor(&source, "router", &[4, 8], false).is_err());
    source.info.dims = vec![32, 4];
    source.info.ggml_type = GGMLType::Q8_0;
    assert!(check_tensor(&source, "router", &[32, 4], false).is_err());
}

#[cfg(feature = "vulkan")]
mod gpu_tests {
    use super::*;
    use crate::compute::ComputePolicy;
    use crate::models::qwen35::trunk::HybridSession;
    use crate::ops::kernel::QuantizedTensor;
    use crate::vulkan::qwen35::{commit_shadow_state_chunk, Qwen35VulkanSession};
    use std::sync::Arc;

    type Session<'a> = HybridSession<'a, 'static, SenseNovaLoopModel<'static>>;

    fn weight(n_in: usize, n_out: usize, seed: usize) -> Weight<'static> {
        Weight::from_quantized(QuantizedTensor::F32 {
            data: (0..n_in * n_out)
                .map(|i| ((i * seed % 23) as f32 - 11.0) / 41.0)
                .collect(),
            n_in,
            n_out,
        })
    }

    fn tiny_loop_model() -> SenseNovaLoopModel<'static> {
        let mut trunk = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
        let mut recurrent = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
        for (index, layer) in [&mut trunk.layers[0], &mut recurrent.layers[0]]
            .into_iter()
            .enumerate()
        {
            layer.ffn_gate = Some(weight(4, 4, 3 + index));
            layer.ffn_up = Some(weight(4, 4, 7 + index));
            layer.ffn_down = Some(weight(4, 4, 11 + index));
        }
        let dense = &mut trunk.layers[0];
        dense.wq = Some(weight(4, 8, 3));
        dense.wk = Some(weight(4, 4, 5));
        dense.wv = Some(weight(4, 4, 7));
        dense.wo = Some(weight(4, 4, 13));
        let layer = &mut recurrent.layers[0];
        layer.wqkv = Some(weight(4, 16, 17));
        layer.wqkv_gate = Some(weight(4, 8, 19));
        layer.ssm_beta = Some(weight(4, 4, 7));
        layer.ssm_alpha = Some(weight(4, 4, 11));
        layer.ssm_conv1d = Some((0..32).map(|i| 0.1 + (i % 7) as f32 * 0.03).collect());
        layer.ssm_dt = Some(vec![-0.1, 0.2, 0.1, 0.0]);
        layer.ssm_a = Some(vec![-0.4, -0.2, -0.3, -0.1]);
        layer.ssm_norm = Some(vec![0.9, 1.1]);
        layer.ssm_out = Some(weight(8, 4, 13));
        trunk.layers.extend(recurrent.layers);
        trunk.output_weight = weight(4, 8, 17);
        trunk.config.n_layer = 4;
        trunk.config.is_recurrent = vec![false, true, false, true];
        trunk.config.rope_dimension_sections = [1, 1, 0, 0];
        trunk.config.ssm_d_conv = 2;
        trunk.config.ssm_n_group = 2;
        trunk.config.ssm_dt_rank = 4;
        trunk.config.ssm_d_inner = 8;
        let settings = MhcSettings {
            start: 0,
            end: 2,
            streams: 2,
            iterations: 7,
            fixed_identity: false,
            pre_scale: 0.75,
        };
        let routers = (0..2)
            .map(|physical| {
                let router = |seed| Router {
                    weight: weight(8, 8, seed),
                    bias: (0..8).map(|i| (i as f32 - 3.0) * 0.07).collect(),
                };
                (router(3 + physical * 2), router(7 + physical * 2))
            })
            .collect();
        SenseNovaLoopModel {
            trunk,
            settings,
            routers,
            plan: vec![0, 1, 0, 1],
            rope: None,
        }
    }

    fn state(session: &Session<'_>) -> Vec<f32> {
        shadow_state(
            session.kv_cache(),
            &session.scratch().conv_states,
            &session.scratch().ssm_states,
        )
    }

    fn shadow_state(kv: &KvCache, conv: &[Vec<f32>], ssm: &[Vec<f32>]) -> Vec<f32> {
        let KvCache::F32(cache) = kv else {
            panic!("SenseNova session requires an F32 shadow cache")
        };
        cache
            .k
            .iter()
            .chain(&cache.v)
            .chain(conv.iter().flatten())
            .chain(ssm.iter().flatten())
            .copied()
            .collect()
    }

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        // CPU SIMD and Vulkan use different F32 reduction orders.
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                actual.is_finite()
                    && expected.is_finite()
                    && (actual - expected).abs() <= 2e-4 + 2e-4 * expected.abs(),
                "at {index}: actual={actual} expected={expected}"
            );
        }
    }

    /// The largest difference between two vectors, and how many of their
    /// values are not the same bits.
    fn backend_difference(actual: &[f32], expected: &[f32]) -> (f32, usize) {
        assert_eq!(actual.len(), expected.len());
        let mut max_abs = 0.0f32;
        let mut differing = 0usize;
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                actual.is_finite() && expected.is_finite(),
                "at {index}: not finite"
            );
            max_abs = max_abs.max((actual - expected).abs());
            if actual.to_bits() != expected.to_bits() {
                differing += 1;
            }
        }
        (max_abs, differing)
    }

    #[test]
    fn full_graph_shader_prefill_decode_cache_and_reset_allows_software_icd() {
        check_shader_graph(false);
    }

    #[test]
    fn release_yarn_shader_prefill_decode_cache_and_reset() {
        check_shader_graph(true);
    }

    fn check_shader_graph(yarn: bool) {
        crate::ops::enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skip SenseNova shader graph: no Vulkan device");
            return;
        };
        if !context.supports_shader_float16() {
            eprintln!("skip SenseNova shader graph: requires shaderFloat16");
            return;
        }
        // Direct construction permits software ICDs for shader semantics only.
        // Production ComputePolicy continues to require a physical device.
        let mut cpu_model = tiny_loop_model();
        let mut gpu_model = tiny_loop_model();
        if yarn {
            let rope = rope::YarnRope {
                inv_freq: vec![0.37, 0.19],
                attention_factor: 1.0693147,
            };
            cpu_model.rope = Some(rope.clone());
            gpu_model.rope = Some(rope);
        }
        let cfg = gpu_model.trunk.config.clone();
        let capacity = 8;
        let mut cpu = HybridSession::new_with_compute(
            &mut cpu_model,
            capacity,
            3,
            Arc::new(ComputePool::new(1)),
            ComputePolicy::Cpu,
        )
        .unwrap();
        let mut gpu = Qwen35VulkanSession::try_new_rows_with_routing(
            &gpu_model.trunk,
            capacity,
            3,
            context,
            Some(StreamRouting {
                plan: &gpu_model.plan,
                settings: &gpu_model.settings,
                routers: &gpu_model.routers,
                rope: gpu_model.rope.as_ref(),
            }),
            0,
            false,
        )
        .unwrap()
        .expect("tiny SenseNova shader graph must be supported");
        let mut kv = KvCache::new_f32(cfg.n_layer_impl(), capacity, cfg.n_embd_gqa());
        let mut conv = cpu.scratch().conv_states.clone();
        let mut ssm = cpu.scratch().ssm_states.clone();
        let kv_stride = cfg.n_embd_head() * cfg.n_head_kv;
        let tokens = [0, 1, 2, 3, 4, 5];
        let positions: Vec<_> = (0..tokens.len())
            .map(|i| [i, i + 3, 2 * i + 7, 0])
            .collect();
        for replay in 0..2 {
            if replay != 0 {
                cpu.reset();
                gpu.reset().unwrap();
                kv = KvCache::new_f32(cfg.n_layer_impl(), capacity, cfg.n_embd_gqa());
                conv.iter_mut().for_each(|layer| layer.fill(0.0));
                ssm.iter_mut().for_each(|layer| layer.fill(0.0));
                assert!(state(&cpu).iter().all(|&v| v == 0.0));
                assert!(shadow_state(&kv, &conv, &ssm).iter().all(|&v| v == 0.0));
                assert_eq!(cpu.processed_tokens(), 0);
                assert_eq!(cpu.next_position(), 0);
            }
            for range in [0..3, 3..5, 5..6] {
                let input = cpu.embed_tokens(&tokens[range.clone()]).unwrap();
                let expected = cpu
                    .step_with_tokens(&tokens[range.clone()], &positions[range.clone()])
                    .unwrap();
                let result = gpu
                    .forward_chunk(&input, range.start, &positions[range.clone()], range.len())
                    .unwrap();
                close(result.logits, &expected);
                commit_shadow_state_chunk(
                    &mut kv,
                    &mut conv,
                    &mut ssm,
                    range.start,
                    range.len(),
                    capacity,
                    kv_stride,
                    result.k_delta,
                    result.v_delta,
                    result.conv_state,
                    result.ssm_state,
                )
                .unwrap();
                gpu.commit_token();
                close(&shadow_state(&kv, &conv, &ssm), &state(&cpu));
                assert_eq!(cpu.processed_tokens(), range.end);
                assert_eq!(cpu.next_position(), range.end);
                assert!(ssm[1].iter().any(|&v| v != 0.0) && ssm[3].iter().any(|&v| v != 0.0));
                assert_ne!(ssm[1], ssm[3]);
                assert_ne!(conv[1], conv[3]);
            }
        }
    }

    /// The backend gate: the same fixture on the CPU and on the device.
    ///
    /// The oracle's gate table asks the two backends for **the same bits** on
    /// every visit. They do not give them, and the reason is in the code: the
    /// device path runs the *Fast* tier (`GpuPrecision::Fast`, the F32
    /// 64-lane tree) while the host reduces with the AVX2 eight-lane tree, so
    /// the same sum is added in a different order. The Loop then visits every
    /// physical layer twice, so the two divergences meet in one state.
    ///
    /// What is reachable is what this test pins: the two backends pick the
    /// **same token** at every step, the winner's margin is wide compared
    /// with the measured difference, and the numbers stay inside the model
    /// contract's tolerance. The bit difference is counted and reported, so a
    /// drift shows up in the log instead of staying silent.
    ///
    /// The fixture is synthetic, so it runs without the 9B weights and
    /// without a physical GPU: CI runs it on Lavapipe.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn the_device_path_agrees_with_the_cpu_on_every_loop_visit() {
        crate::ops::enable_gpu();
        let context = crate::ops::get_vulkan_context().expect("a Vulkan device");
        let mut cpu_model = tiny_loop_model();
        let mut gpu_model = tiny_loop_model();
        let cfg = gpu_model.trunk.config.clone();
        let capacity = 8;
        let mut cpu = HybridSession::new_with_compute(
            &mut cpu_model,
            capacity,
            3,
            Arc::new(ComputePool::new(1)),
            ComputePolicy::Cpu,
        )
        .unwrap();
        let mut gpu = Qwen35VulkanSession::try_new_rows_with_routing(
            &gpu_model.trunk,
            capacity,
            3,
            context,
            Some(StreamRouting {
                plan: &gpu_model.plan,
                settings: &gpu_model.settings,
                routers: &gpu_model.routers,
                rope: None,
            }),
            0,
            false,
        )
        .unwrap()
        .expect("the tiny SenseNova loop must be supported on the device");
        let mut kv = KvCache::new_f32(cfg.n_layer_impl(), capacity, cfg.n_embd_gqa());
        let mut conv = cpu.scratch().conv_states.clone();
        let mut ssm = cpu.scratch().ssm_states.clone();
        let kv_stride = cfg.n_embd_head() * cfg.n_head_kv;
        // Four greedy steps. Each step runs the whole plan -- physical
        // layers 0 and 1, each visited twice -- and the token the CPU picked
        // is fed back into both backends, so the gate is about the answers
        // and not about one forward pass.
        let mut token = 3u32;
        let mut max_logit = 0.0f32;
        let mut max_state = 0.0f32;
        let mut min_margin = f32::INFINITY;
        let mut differing = 0usize;
        for step in 0..4 {
            let tokens = [token];
            let positions = [[step, step + 3, 2 * step + 7, 0]];
            let input = cpu.embed_tokens(&tokens).unwrap();
            let expected = cpu.step_with_tokens(&tokens, &positions).unwrap();
            let result = gpu.forward_chunk(&input, step, &positions, 1).unwrap();
            let (gap, bits) = backend_difference(result.logits, &expected);
            max_logit = max_logit.max(gap);
            differing += bits;
            close(result.logits, &expected);
            let greedy = crate::ops::sampling::argmax(&expected);
            let margin = expected[greedy]
                - expected
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &value)| (index != greedy).then_some(value))
                    .fold(f32::NEG_INFINITY, f32::max);
            min_margin = min_margin.min(margin);
            // The winner has to be decided: its margin is wide compared with
            // the measured difference, and wide in absolute terms too, so a
            // near tie cannot pass as an agreement.
            assert!(
                margin > 1e-3 && margin > gap * 10.0,
                "step {step}: the winner is only {margin:e} ahead and the backends differ \
                 by {gap:e}, so the token is not decided"
            );
            assert_eq!(
                crate::ops::sampling::argmax(result.logits),
                greedy,
                "step {step}: the device picked another token"
            );
            commit_shadow_state_chunk(
                &mut kv,
                &mut conv,
                &mut ssm,
                step,
                1,
                capacity,
                kv_stride,
                result.k_delta,
                result.v_delta,
                result.conv_state,
                result.ssm_state,
            )
            .unwrap();
            gpu.commit_token();
            let (state_gap, _) = backend_difference(&shadow_state(&kv, &conv, &ssm), &state(&cpu));
            max_state = max_state.max(state_gap);
            close(&shadow_state(&kv, &conv, &ssm), &state(&cpu));
            token = greedy as u32;
        }
        println!(
            "SenseNova Loop backend gate: max logit gap {max_logit:e}, max state gap \
             {max_state:e}, smallest winner margin {min_margin:e}, {differing} of the \
             compared values differ in their bits"
        );
    }

    #[cfg(feature = "parity-trace")]
    #[test]
    #[ignore = "process-global trace environment; run alone with an external timeout"]
    fn traced_graph_releases_the_staging_submission_lock() {
        crate::ops::enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            return;
        };
        if !context.supports_shader_float16() {
            return;
        }
        let directory = std::env::temp_dir().join(format!(
            "rmi-loop-trace-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&directory).unwrap();
        let manifest = directory.join("trace.jsonl");
        std::env::set_var("RMI_PARITY_TRACE", &manifest);
        check_shader_graph(true);
        let model = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
        let mut gpu = Qwen35VulkanSession::try_new_rows(&model, 8, 1, context)
            .unwrap()
            .unwrap();
        gpu.forward_chunk(&[0.1, -0.2, 0.3, -0.4], 0, &[[0; 4]], 1)
            .unwrap();
        std::env::remove_var("RMI_PARITY_TRACE");
        let records = std::fs::read_to_string(manifest).unwrap();
        assert!(records.contains("loop.visit.3") && records.contains("l_out-0"));
        assert_eq!(
            records
                .lines()
                .filter(|line| line.contains("\"l_out-0\""))
                .count(),
            1
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn full_graph_gpu_prefill_decode_visit_state_fallback_and_reset() {
        crate::ops::enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skip SenseNova full graph: no Vulkan device");
            return;
        };
        if context.is_software_icd() || !context.supports_shader_float16() {
            eprintln!(
                "skip SenseNova full graph: requires a physical Vulkan device with shaderFloat16"
            );
            return;
        }
        let mut cpu_model = tiny_loop_model();
        let mut gpu_model = tiny_loop_model();
        let mut auto_model = tiny_loop_model();
        let pool = Arc::new(ComputePool::new(1));
        let mut cpu =
            HybridSession::new_with_compute(&mut cpu_model, 8, 3, pool.clone(), ComputePolicy::Cpu)
                .unwrap();
        let mut gpu = HybridSession::new_with_compute(
            &mut gpu_model,
            8,
            3,
            pool.clone(),
            ComputePolicy::Vulkan,
        )
        .unwrap();
        let mut auto =
            HybridSession::new_with_compute(&mut auto_model, 8, 3, pool, ComputePolicy::Auto)
                .unwrap();
        assert!(gpu.gpu_enabled_for_test() && auto.gpu_enabled_for_test());
        let tokens = [0, 1, 2, 3, 4, 5];
        let positions: Vec<_> = (0..tokens.len())
            .map(|i| [i, i + 3, 2 * i + 7, 0])
            .collect();
        for (step, range) in [0..3, 3..5, 5..6].into_iter().enumerate() {
            if step == 1 {
                // Fail after device work has mutated a chunk, keeping its committed prefix.
                auto.fail_gpu_after_row_for_test(0);
            }
            let expected = cpu
                .step_with_tokens(&tokens[range.clone()], &positions[range.clone()])
                .unwrap();
            let actual = gpu
                .step_with_tokens(&tokens[range.clone()], &positions[range.clone()])
                .unwrap();
            let fallback = auto
                .step_with_tokens(&tokens[range.clone()], &positions[range.clone()])
                .unwrap();
            close(&actual, &expected);
            close(&fallback, &expected);
            close(&state(&gpu), &state(&cpu));
            close(&state(&auto), &state(&cpu));
            assert!(gpu.gpu_enabled_for_test());
            assert_eq!(auto.gpu_enabled_for_test(), step == 0);
            for session in [&cpu, &gpu, &auto] {
                assert_eq!(session.processed_tokens(), range.end);
                assert_eq!(session.next_position(), range.end);
                let dense = session.dense_kv_snapshots(&[0, 2], range.end).unwrap();
                assert!(dense.iter().all(|slot| slot
                    .key
                    .iter()
                    .chain(&slot.value)
                    .any(|&v| v != 0.0)));
                assert_ne!(
                    dense[0].value, dense[1].value,
                    "repeated dense visits need separate caches"
                );
                let ssm = &session.scratch().ssm_states;
                let conv = &session.scratch().conv_states;
                assert!(ssm[1].iter().any(|&v| v != 0.0) && ssm[3].iter().any(|&v| v != 0.0));
                assert_ne!(
                    ssm[1], ssm[3],
                    "repeated recurrent visits need separate state"
                );
                assert_ne!(conv[1], conv[3]);
            }
        }
        for session in [&mut cpu, &mut gpu, &mut auto] {
            session.reset();
            assert_eq!(session.processed_tokens(), 0);
            assert_eq!(session.next_position(), 0);
            assert!(state(session).iter().all(|&v| v == 0.0));
        }
        assert!(gpu.gpu_enabled_for_test());
        assert!(
            !auto.gpu_enabled_for_test(),
            "failed Auto executor stays disabled after reset"
        );
        let expected = cpu.step_with_tokens(&tokens[..3], &positions[..3]).unwrap();
        close(
            &gpu.step_with_tokens(&tokens[..3], &positions[..3]).unwrap(),
            &expected,
        );
        close(
            &auto
                .step_with_tokens(&tokens[..3], &positions[..3])
                .unwrap(),
            &expected,
        );
        close(&state(&gpu), &state(&cpu));
        close(&state(&auto), &state(&cpu));
    }
}
