use super::*;

fn plan(depth: usize) -> LoopPlan {
    LoopPlan::build(24, depth, 8, 8, 8).expect("plan")
}

#[test]
fn loop_plan_expands_the_physical_stack() {
    let plan = plan(2);
    assert_eq!(plan.len(), 32);
    assert_eq!(plan.visits[..8], [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(plan.visits[8..16], [8, 9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(plan.visits[16..24], [8, 9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(plan.visits[24..], [16, 17, 18, 19, 20, 21, 22, 23]);
    // The core runs twice, the prelude and the coda once.
    assert_eq!(plan.first_occurrence(8), Some(8));
    assert_eq!(plan.first_occurrence(15), Some(15));
    assert_eq!(plan.first_occurrence(16), Some(24));
    assert!(plan.is_core(8));
    assert!(plan.is_core(15));
    assert!(!plan.is_core(7));
    assert!(!plan.is_core(16));
}

#[test]
fn loop_plan_covers_the_three_release_depths() {
    assert_eq!(plan(1).len(), 24);
    assert_eq!(plan(2).len(), 32);
    assert_eq!(plan(3).len(), 40);
}

#[test]
fn loop_plan_rejects_a_layout_that_misses_the_stack() {
    assert!(LoopPlan::build(24, 2, 8, 8, 7).is_err());
    assert!(LoopPlan::build(24, 0, 8, 8, 8).is_err());
}

#[test]
fn injection_removes_the_retained_component_along_the_write() {
    // One token, two channels.  The retained state is (1, 0); the write is
    // (1, 1).  The retained state's component along the write is removed
    // before the write is added back.
    let mut state = vec![1.0, 0.0];
    let write = vec![1.0, 1.0];
    let decay = vec![1.0, 1.0];
    inject(&mut state, &write, &decay, Some(0.0)).unwrap();
    // coefficient = (1 * 1 + 0 * 1) / (1 + 1) = 0.5
    // retained = (1 - 0.5, 0 - 0.5) = (0.5, -0.5); result = (1.5, 0.5)
    assert!((state[0] - 1.5).abs() < 1e-6, "{state:?}");
    assert!((state[1] - 0.5).abs() < 1e-6, "{state:?}");
}

#[test]
fn injection_without_an_epsilon_only_adds_the_write() {
    let mut state = vec![1.0, 0.0];
    let write = vec![1.0, 1.0];
    let decay = vec![0.5, 0.5];
    inject(&mut state, &write, &decay, None).unwrap();
    // retained = state * decay = (0.5, 0); result = retained + write.
    assert!((state[0] - 1.5).abs() < 1e-6, "{state:?}");
    assert!((state[1] - 1.0).abs() < 1e-6, "{state:?}");
}

#[test]
fn injection_decays_per_channel() {
    let mut state = vec![2.0, 4.0];
    let write = vec![0.0, 0.0];
    let decay = vec![0.5, 0.25];
    inject(&mut state, &write, &decay, None).unwrap();
    assert!((state[0] - 1.0).abs() < 1e-6, "{state:?}");
    assert!((state[1] - 1.0).abs() < 1e-6, "{state:?}");
}

#[test]
fn injection_works_on_a_batch_of_rows() {
    let mut state = vec![1.0, 0.0, 2.0, 0.0];
    let write = vec![1.0, 1.0, 1.0, 1.0];
    let decay = vec![1.0, 1.0];
    inject(&mut state, &write, &decay, Some(0.0)).unwrap();
    // The coefficient is per row: the first row gives 1 / 2 = 0.5, the
    // second gives 2 / 2 = 1.
    assert!((state[0] - 1.5).abs() < 1e-6, "{state:?}");
    assert!((state[1] - 0.5).abs() < 1e-6, "{state:?}");
    assert!((state[2] - 2.0).abs() < 1e-6, "{state:?}");
    assert!((state[3] - 0.0).abs() < 1e-6, "{state:?}");
}

#[test]
fn injection_rejects_mismatched_shapes() {
    let mut state = vec![1.0, 0.0, 3.0];
    assert!(inject(&mut state, &[1.0, 1.0], &[1.0, 1.0], None).is_err());
    assert!(inject(&mut state, &[1.0, 1.0, 1.0], &[1.0, 1.0], None).is_err());
}

/// The converted package must read back with the contract the converter
/// wrote: the language model's dimensions, the loop's plan and the music
/// token block.
///
/// ```sh
/// RMI_ACE_MUSIC_MODEL=... cargo test --profile release-fast --lib ace_music -- --ignored
/// ```
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn real_package_matches_the_contract() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let config = AceMusicConfig::from_source(source.as_ref()).unwrap();
    assert_eq!(config.trunk.n_embd, 2048);
    assert_eq!(config.trunk.n_layer, 24);
    assert_eq!(config.trunk.n_ff, 6144);
    assert_eq!(config.trunk.vocab_size, 280845);
    assert_eq!(config.trunk.n_head, 8);
    assert_eq!(config.trunk.n_head_kv, 2);
    assert_eq!(config.trunk.key_length, 256);
    assert_eq!(config.trunk.conv_dim(), 6144);
    assert_eq!(config.trunk.value_dim(), 2048);
    assert_eq!(config.plan.len(), 32);
    assert_eq!(config.plan.depth, 2);
    assert_eq!(config.injection, Injection::Orthogonal);
    assert!((config.ortho_eps - 1e-6).abs() < 1e-12);
    assert_eq!(config.state_seed, 42);
    assert_eq!(config.music_token_first, 248077);
    assert_eq!(config.music_token_last, 280844);
    assert!(config.is_music_token(248077));
    assert!(config.is_music_token(280844));
    assert!(!config.is_music_token(248076));

    // The language model carries the Qwen3.5 trunk's own names, so the stock
    // loader reads it; the other components keep their namespaces.
    for name in [
        "token_embd.weight",
        "output_norm.weight",
        "blk.0.attn_qkv.weight",
        "blk.0.ssm_a",
        "blk.3.attn_q.weight",
        "blk.23.ffn_down.weight",
    ] {
        assert!(
            source.tensor_info(name).is_some(),
            "missing {name} in the language model"
        );
    }
    assert!(source.tensor_info("loop.projection.weight").is_some());
    assert!(source.tensor_info("dit.model.flow_head.weight").is_some());
    assert!(source.tensor_info("decoder.output_conv.weight").is_some());
    assert!(source.tensor_info("drafter.output.weight").is_some());
}
