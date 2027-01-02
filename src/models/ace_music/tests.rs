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

/// The injection runs at the first visit of every pass over the core, and
/// nowhere else: the device graph is cut there.
#[test]
fn loop_plan_names_the_visits_that_start_a_core_block() {
    assert_eq!(plan(1).core_starts(), vec![8]);
    assert_eq!(plan(2).core_starts(), vec![8, 16]);
    assert_eq!(plan(3).core_starts(), vec![8, 16, 24]);
    let plan = plan(3);
    assert_eq!(plan.core_starts().len(), plan.depth);
    for &start in &plan.core_starts() {
        assert_eq!(
            plan.visits[start..start + plan.core],
            (plan.prelude..plan.prelude + plan.core).collect::<Vec<_>>()
        );
    }
}

#[test]
fn loop_plan_rejects_a_layout_that_misses_the_stack() {
    assert!(LoopPlan::build(24, 2, 8, 8, 7).is_err());
    assert!(LoopPlan::build(24, 0, 8, 8, 8).is_err());
}

/// The upstream's gated delta net normalization differs from the trunk's
/// default, and the difference is the epsilon's placement.
#[test]
fn the_upstream_normalization_adds_the_epsilon_to_the_sum() {
    // A small norm, the way the diffusion transformer's towers have them:
    // the epsilon's placement only shows when the sum of squares is close to
    // it.
    let values = [0.03f32, 0.04f32];
    let mut upstream = values;
    super::upstream_l2_norm(&mut upstream, 1e-6);
    let sum = 0.03f32 * 0.03 + 0.04 * 0.04;
    let scale = 1.0f32 / (sum + 1e-6).sqrt();
    assert!((upstream[0] - 0.03 * scale).abs() < 1e-9, "{upstream:?}");
    assert!((upstream[1] - 0.04 * scale).abs() < 1e-9, "{upstream:?}");

    // The trunk's default floors the norm with the epsilon instead, so the
    // two differ by `eps / (2 * sum)` relative.
    let mut floored = values;
    let other = 1.0f32 / sum.sqrt().max(1e-6);
    for value in floored.iter_mut() {
        *value *= other;
    }
    let difference = (upstream[0] - floored[0]).abs() / floored[0].abs();
    assert!(
        (1e-4..1e-3).contains(&difference),
        "the two formulas differ by {difference}"
    );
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

/// The upstream's prompt for the reference run: the system turn, the caption,
/// the lyric line and the assistant opener -- `contract.build_chat_prompt`
/// over `contract.prepare_user_prompt`, which is what the reference runtime
/// feeds. The plan stage's `# Reference … use_abc` block is a *stage* prompt
/// and is deliberately not part of this one.
const UPSTREAM_PROMPT: &str = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n# Caption\na warm acoustic guitar\n\n# Lyric\n[Instrumental]\n<|im_end|>\n<|im_start|>assistant\n";

/// The ids the reference tokenizer produces for it.
const UPSTREAM_PROMPT_IDS: &[u32] = &[
    248045, 8678, 198, 2, 28103, 198, 30097, 7455, 40355, 10885, 3018, 383, 279, 2574, 4530, 25,
    248046, 198, 248045, 846, 198, 2, 36356, 198, 64, 7948, 42606, 16488, 271, 2, 15482, 2147, 198,
    58, 54431, 278, 60, 198, 248046, 198, 248045, 74455, 198,
];

/// The tokenizer contract: the package's own tokenizer has to produce the
/// reference's ids for the reference's prompt.
///
/// A difference here is a **discrete** contract failure -- the model would be
/// fed a different prompt than the one it was compared against -- so it is
/// compared exactly, not within a tolerance.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_package_tokenizer_matches_the_reference_ids() {
    use crate::core::tokenizer::EncodeOptions;

    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let tokenizer =
        crate::BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap();
    let ids = tokenizer.encode(
        UPSTREAM_PROMPT,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    );
    println!("[ace-music] prompt ids ({}): {ids:?}", ids.len());
    assert_eq!(
        ids, UPSTREAM_PROMPT_IDS,
        "the package's tokenizer produced different ids than the reference"
    );
}

/// The HTTP entry's prompt has to be the reference's prompt too.
///
/// `build_qwen_chat_prompt` is what the server renders a ChatML request with,
/// and it encodes the role line, the content and the separator separately --
/// a BPE merge across those boundaries would make the server's prompt differ
/// from the one the reference was run with, which no logit comparison would
/// ever notice.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_chat_renderer_matches_the_reference_ids() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let tokenizer =
        crate::BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap();
    let ids = crate::prompt::build_qwen_chat_prompt(
        &tokenizer,
        &[
            crate::prompt::QwenMessage {
                role: "system",
                content:
                    "# Instruction\nGenerate audio semantic tokens based on the given conditions:",
            },
            crate::prompt::QwenMessage {
                role: "user",
                content: "# Caption\na warm acoustic guitar\n\n# Lyric\n[Instrumental]\n",
            },
        ],
        true,
    )
    .unwrap();
    println!("[ace-music] rendered ids ({}): {ids:?}", ids.len());
    assert_eq!(
        ids, UPSTREAM_PROMPT_IDS,
        "the chat renderer produced a different prompt than the reference"
    );
}

/// The **server's** prompt has to be the reference's prompt too.
///
/// `build_qwen_chat_prompt` is the renderer, but the server's `build_prompt`
/// is the wrapper around it, and the wrapper is where the turn's whitespace
/// is decided: the Qwen3.5 path trims it, and trimming the user turn dropped
/// the upstream prompt's trailing newline — one token short of the
/// reference's 43.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_server_entry_matches_the_reference_ids() {
    use crate::app::server::api::protocol::Message;
    use crate::prompt::tool::ToolChoice;

    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let tokenizer =
        crate::BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap();
    let messages = vec![
        Message {
            role: "system".into(),
            text: "# Instruction\nGenerate audio semantic tokens based on the given conditions:"
                .into(),
            calls: vec![],
            call_id: None,
            images: vec![],
        },
        Message {
            role: "user".into(),
            text: "# Caption\na warm acoustic guitar\n\n# Lyric\n[Instrumental]\n".into(),
            calls: vec![],
            call_id: None,
            images: vec![],
        },
    ];
    let jinja = crate::prompt::jinja::Options {
        jinja: false,
        file: None,
    };
    let (ids, images) = crate::app::server::api::tools::build_prompt(
        source.as_ref(),
        &tokenizer,
        crate::models::ace_music::ARCH,
        &messages,
        &[],
        &ToolChoice::Auto,
        None,
        &jinja,
        None,
    )
    .unwrap();
    assert!(images.is_empty());
    println!("[ace-music] server ids ({}): {ids:?}", ids.len());
    assert_eq!(
        ids, UPSTREAM_PROMPT_IDS,
        "the server's prompt differs from the reference"
    );
}
