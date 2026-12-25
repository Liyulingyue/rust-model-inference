//! Kreflux-Reward-9B: Qwen3.5 text trunk + scalar reward head.
//!
//! The checkpoint renders a user/assistant conversation with the shipped
//! template (thinking disabled), tokenizes it without adding BOS/EOS, keeps
//! the final non-pad token's normalized hidden state, and projects it through
//! `score.weight` to one finite scalar logit. The score is relative within a
//! prompt; it is intentionally not sigmoided or softmaxed.

use std::sync::Arc;

use crate::compute::ComputePolicy;
use crate::core::scratchpad::KvFormat;
use crate::core::tensor::{GGMLType, MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::models::qwen35::trunk::{build_qwen35_positions, Qwen35Model, Qwen35Session};
use crate::prompt::jinja::{ChatMessage, JinjaChatTemplate, SpecialTokens};

pub const ARCHITECTURE: &str = "qwen35";
pub const TASK: &str = "scalar_reward";
pub const PROMPT_FORMAT: &str = "kreflux_reward_v1";
pub const DEFAULT_MAX_TOKENS: usize = 4096;

fn meta_str<'a>(source: &'a dyn TensorSource, key: &str) -> Option<&'a str> {
    source.metadata(key).and_then(MetaValue::to_string_val)
}

/// Validate the discrete reward-model contract before loading the trunk.
pub fn validate_reward_contract(source: &dyn TensorSource) -> Result<(), String> {
    let arch = meta_str(source, "general.architecture").unwrap_or_default();
    if arch != ARCHITECTURE {
        return Err(format!(
            "Kreflux reward requires architecture {ARCHITECTURE:?}, got {arch:?}"
        ));
    }
    for (key, expected) in [
        ("qwen35.block_count", 32),
        ("qwen35.embedding_length", 4096),
        ("qwen35.context_length", 262_144),
    ] {
        let actual = source.metadata(key).and_then(MetaValue::to_u64);
        if actual != Some(expected) {
            return Err(format!(
                "Kreflux reward requires {key}={expected}, got {actual:?}"
            ));
        }
    }
    let task = meta_str(source, "qwen35.classifier.task").unwrap_or_default();
    if task != TASK {
        return Err(format!(
            "Kreflux reward requires qwen35.classifier.task={TASK:?}, got {task:?}"
        ));
    }
    let prompt_format = meta_str(source, "qwen35.classifier.prompt_format").unwrap_or_default();
    if prompt_format != PROMPT_FORMAT {
        return Err(format!(
            "Kreflux reward requires qwen35.classifier.prompt_format={PROMPT_FORMAT:?}, got {prompt_format:?}"
        ));
    }
    let pooling = source
        .metadata("qwen35.pooling_type")
        .and_then(MetaValue::to_u64);
    if pooling != Some(3) {
        return Err(format!(
            "Kreflux reward requires last-token pooling (qwen35.pooling_type=3), got {pooling:?}"
        ));
    }
    let labels = source
        .metadata("qwen35.classifier.num_labels")
        .and_then(MetaValue::to_u64);
    if labels != Some(1) {
        return Err(format!(
            "Kreflux reward requires one scalar label, got qwen35.classifier.num_labels={labels:?}"
        ));
    }
    let head = source
        .tensor_info("cls.output.weight")
        .ok_or("Kreflux reward is missing cls.output.weight")?;
    if head.dims != [4096, 1] {
        return Err(format!(
            "Kreflux reward cls.output.weight must have GGUF shape [4096, 1], got {:?}",
            head.dims
        ));
    }
    if !matches!(
        head.ggml_type,
        GGMLType::F32 | GGMLType::F16 | GGMLType::BF16
    ) {
        return Err(format!(
            "Kreflux reward cls.output.weight must stay unquantized (F32/F16/BF16), got {:?}",
            head.ggml_type
        ));
    }
    if source.tensor_info("output.weight").is_some() {
        return Err("Kreflux reward must not contain an LM-head output.weight".into());
    }
    if source
        .metadata("qwen35.nextn_predict_layers")
        .and_then(MetaValue::to_u64)
        .unwrap_or(0)
        != 0
    {
        return Err("Kreflux reward must not declare MTP/nextn layers".into());
    }
    let template = meta_str(source, "tokenizer.chat_template").unwrap_or_default();
    if template.trim().is_empty() {
        return Err("Kreflux reward is missing tokenizer.chat_template".into());
    }
    let tokenizer_model = meta_str(source, "tokenizer.ggml.model").unwrap_or_default();
    if tokenizer_model != "gpt2" {
        return Err(format!(
            "Kreflux reward requires tokenizer.ggml.model=\"gpt2\", got {tokenizer_model:?}"
        ));
    }
    let pretokenizer = meta_str(source, "tokenizer.ggml.pre").unwrap_or_default();
    if pretokenizer != "qwen35" {
        return Err(format!(
            "Kreflux reward requires tokenizer.ggml.pre=\"qwen35\", got {pretokenizer:?}"
        ));
    }
    if !matches!(
        source.metadata("tokenizer.ggml.normalizer.nfc"),
        Some(MetaValue::Bool(true))
    ) {
        return Err("Kreflux reward requires tokenizer.ggml.normalizer.nfc=true".into());
    }
    let eos = source
        .metadata("tokenizer.ggml.eos_token_id")
        .and_then(MetaValue::to_u64);
    if eos != Some(248_046) {
        return Err(format!(
            "Kreflux reward requires EOS token id 248046, got {eos:?}"
        ));
    }
    let pad = source
        .metadata("tokenizer.ggml.padding_token_id")
        .and_then(MetaValue::to_u64);
    if pad != Some(248_044) {
        return Err(format!(
            "Kreflux reward requires padding token id 248044, got {pad:?}"
        ));
    }
    if source.metadata("tokenizer.ggml.bos_token_id").is_some()
        || matches!(
            source.metadata("tokenizer.ggml.add_bos_token"),
            Some(MetaValue::Bool(true))
        )
    {
        return Err("Kreflux reward requires no BOS token".into());
    }
    Ok(())
}

fn truncation_limit(context_length: usize, max_tokens: Option<usize>) -> usize {
    let requested = match max_tokens {
        Some(0) => context_length,
        Some(limit) => limit,
        None => DEFAULT_MAX_TOKENS,
    };
    requested.min(context_length).max(1)
}

fn truncate_left(token_ids: &[u32], limit: usize) -> &[u32] {
    if token_ids.len() <= limit {
        token_ids
    } else {
        &token_ids[token_ids.len() - limit..]
    }
}

/// One loaded reward model. Candidate responses in one `score_responses` call
/// share a session, so the trunk is parsed once per call. The HTTP backend
/// promotes the default 4096-token session to a resident worker session and
/// keeps its Vulkan upload alive across requests.
pub struct Qwen35RewardModel<'a> {
    model: Qwen35Model<'a>,
    tokenizer: Arc<BPETokenizer>,
    template: Arc<JinjaChatTemplate>,
    pool: Arc<ComputePool>,
    prefill_batch_size: usize,
}

impl<'a> Qwen35RewardModel<'a> {
    pub fn from_source(
        source: &'a dyn TensorSource,
        pool: Arc<ComputePool>,
        prefill_batch_size: usize,
    ) -> Result<Self, String> {
        validate_reward_contract(source)?;
        let tokenizer = Arc::new(
            BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
                .map_err(|error| format!("init Kreflux reward tokenizer: {error}"))?,
        );
        let template_source = meta_str(source, "tokenizer.chat_template")
            .ok_or("Kreflux reward is missing tokenizer.chat_template")?;
        let template = Arc::new(
            JinjaChatTemplate::compile_huggingface(template_source, "tokenizer.chat_template")
                .map_err(|error| format!("compile Kreflux reward chat template: {error}"))?,
        );
        let model = Qwen35Model::from_source(source)
            .map_err(|error| format!("load Kreflux reward trunk: {error}"))?;
        if !model.is_classifier() {
            return Err("Kreflux reward has no cls.output.weight".into());
        }
        let probe = model
            .score_logits(&vec![0.0; model.config.n_embd])
            .map_err(|error| format!("load Kreflux reward head: {error}"))?;
        if probe.len() != 1 || !probe[0].is_finite() {
            return Err(format!(
                "Kreflux reward head must return one finite scalar, got {probe:?}"
            ));
        }
        Ok(Self {
            model,
            tokenizer,
            template,
            pool,
            prefill_batch_size: prefill_batch_size.max(1),
        })
    }

    pub fn context_length(&self) -> usize {
        self.model.config.context_limit()
    }

    pub fn render_prompt(&self, prompt: &str, response: &str) -> Result<String, String> {
        render_prompt_with(&self.template, prompt, response)
    }

    pub fn tokenize_prompt(&self, prompt: &str, response: &str) -> Result<Vec<u32>, String> {
        tokenize_prompt_with(&self.tokenizer, &self.template, prompt, response)
    }

    /// Score one response for a prompt. `max_tokens` uses the model-card
    /// contract: `None` defaults to 4096, `Some(0)` means the full context,
    /// and positive values left-truncate to preserve the response and final
    /// template terminator.
    pub fn score_response(
        &mut self,
        prompt: &str,
        response: &str,
        max_tokens: Option<usize>,
    ) -> Result<f32, String> {
        validate_prompt(prompt)?;
        let limit = truncation_limit(self.context_length(), max_tokens);
        let token_ids = self.tokenize_truncated(prompt, response, limit)?;
        self.score_token_sequences(&[token_ids])
            .map(|mut scores| scores.remove(0))
    }

    pub fn score_responses(
        &mut self,
        prompt: &str,
        responses: &[String],
        max_tokens: Option<usize>,
    ) -> Result<Vec<f32>, String> {
        validate_prompt(prompt)?;
        let limit = truncation_limit(self.context_length(), max_tokens);
        let sequences = responses
            .iter()
            .enumerate()
            .map(|(index, response)| {
                self.tokenize_truncated(prompt, response, limit)
                    .map_err(|error| format!("response {index}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.score_token_sequences(&sequences)
    }

    fn tokenize_truncated(
        &self,
        prompt: &str,
        response: &str,
        limit: usize,
    ) -> Result<Vec<u32>, String> {
        tokenize_truncated_with(&self.tokenizer, &self.template, prompt, response, limit)
    }

    fn score_token_sequences(&mut self, sequences: &[Vec<u32>]) -> Result<Vec<f32>, String> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        let capacity = sequences
            .iter()
            .map(Vec::len)
            .max()
            .expect("non-empty token sequences");
        let batch_size = self.prefill_batch_size;
        let pool = Arc::clone(&self.pool);
        let mut session = Qwen35Session::new_for_features(
            &mut self.model,
            capacity,
            batch_size,
            pool,
            ComputePolicy::legacy(),
            KvFormat::F32,
        )
        .map_err(|error| format!("Kreflux reward session: {error}"))?;
        score_session_sequences(&mut session, sequences)
    }

    pub fn into_static_session(
        self: Box<Self>,
        capacity: usize,
    ) -> Result<Qwen35RewardSession, String>
    where
        'a: 'static,
    {
        let leaked: &'static mut Self = Box::leak(self);
        let context_length = leaked.context_length();
        let Self {
            model,
            tokenizer,
            template,
            pool,
            prefill_batch_size,
        } = leaked;
        let tokenizer = Arc::clone(&*tokenizer);
        let template = Arc::clone(&*template);
        let session = Qwen35Session::new_for_features(
            model,
            capacity,
            *prefill_batch_size,
            Arc::clone(&*pool),
            ComputePolicy::legacy(),
            KvFormat::F32,
        )
        .map_err(|error| format!("Kreflux reward session: {error}"))?;
        Ok(Qwen35RewardSession {
            session,
            tokenizer,
            template,
            context_length,
            capacity,
        })
    }
}

/// A resident reward session used by long-lived HTTP workers. The default
/// 4096-token session uploads the trunk once and resets its state between
/// requests. Larger explicit token caps are handled by a fresh model session
/// so the common path does not reserve the full 262,144-token context.
pub struct Qwen35RewardSession {
    session: Qwen35Session<'static, 'static>,
    tokenizer: Arc<BPETokenizer>,
    template: Arc<JinjaChatTemplate>,
    context_length: usize,
    capacity: usize,
}

impl Qwen35RewardSession {
    pub fn can_score(&self, max_tokens: Option<usize>) -> bool {
        truncation_limit(self.context_length, max_tokens) <= self.capacity
    }

    pub fn score_response(
        &mut self,
        prompt: &str,
        response: &str,
        max_tokens: Option<usize>,
    ) -> Result<f32, String> {
        let mut scores = self.score_responses(prompt, &[response.to_owned()], max_tokens)?;
        Ok(scores.remove(0))
    }

    pub fn score_responses(
        &mut self,
        prompt: &str,
        responses: &[String],
        max_tokens: Option<usize>,
    ) -> Result<Vec<f32>, String> {
        validate_prompt(prompt)?;
        let limit = truncation_limit(self.context_length, max_tokens);
        if limit > self.capacity {
            return Err(format!(
                "Kreflux reward token limit {limit} exceeds resident session capacity {}",
                self.capacity
            ));
        }
        let sequences = responses
            .iter()
            .enumerate()
            .map(|(index, response)| {
                tokenize_truncated_with(&self.tokenizer, &self.template, prompt, response, limit)
                    .map_err(|error| format!("response {index}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        score_session_sequences(&mut self.session, &sequences)
    }
}

fn render_prompt_with(
    template: &JinjaChatTemplate,
    prompt: &str,
    response: &str,
) -> Result<String, String> {
    let messages = [
        ChatMessage::text("user", prompt),
        ChatMessage::text("assistant", response),
    ];
    template.render(&messages, false, Some(false), &SpecialTokens::default())
}

fn tokenize_prompt_with(
    tokenizer: &BPETokenizer,
    template: &JinjaChatTemplate,
    prompt: &str,
    response: &str,
) -> Result<Vec<u32>, String> {
    let rendered = render_prompt_with(template, prompt, response)?;
    Ok(tokenizer.encode(
        &rendered,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    ))
}

fn tokenize_truncated_with(
    tokenizer: &BPETokenizer,
    template: &JinjaChatTemplate,
    prompt: &str,
    response: &str,
    limit: usize,
) -> Result<Vec<u32>, String> {
    let token_ids = tokenize_prompt_with(tokenizer, template, prompt, response)?;
    if token_ids.is_empty() {
        return Err("Kreflux reward rendered prompt tokenized to zero tokens".into());
    }
    Ok(truncate_left(&token_ids, limit).to_vec())
}

fn score_session_sequences<'a, 'm>(
    session: &mut Qwen35Session<'a, 'm>,
    sequences: &[Vec<u32>],
) -> Result<Vec<f32>, String> {
    if sequences.is_empty() {
        return Ok(Vec::new());
    }
    let mut scores = Vec::with_capacity(sequences.len());
    for (index, token_ids) in sequences.iter().enumerate() {
        session.reset();
        let (positions, _) = build_qwen35_positions(token_ids, None, &[])
            .map_err(|error| format!("response {index}: Kreflux reward positions: {error}"))?;
        let logits = session
            .forward_classify(token_ids, &positions)
            .map_err(|error| format!("response {index}: Kreflux reward forward: {error}"))?;
        if logits.len() != 1 {
            return Err(format!(
                "response {index}: Kreflux reward head returned {} logits; expected exactly 1",
                logits.len()
            ));
        }
        if !logits[0].is_finite() {
            return Err(format!(
                "response {index}: Kreflux reward head returned a non-finite score"
            ));
        }
        scores.push(logits[0]);
    }
    Ok(scores)
}

fn validate_prompt(prompt: &str) -> Result<(), String> {
    if prompt.trim().is_empty() {
        return Err("Kreflux reward prompt must be non-empty".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{GGMLType, TensorInfo};
    use std::collections::HashMap;

    struct RewardSource {
        metadata: HashMap<String, MetaValue>,
        tensors: HashMap<String, TensorInfo>,
    }

    impl RewardSource {
        fn valid() -> Self {
            let metadata = HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("qwen35".into()),
                ),
                ("qwen35.block_count".into(), MetaValue::Uint32(32)),
                ("qwen35.embedding_length".into(), MetaValue::Uint32(4096)),
                ("qwen35.context_length".into(), MetaValue::Uint32(262_144)),
                (
                    "qwen35.classifier.task".into(),
                    MetaValue::String(TASK.into()),
                ),
                (
                    "qwen35.classifier.prompt_format".into(),
                    MetaValue::String(PROMPT_FORMAT.into()),
                ),
                ("qwen35.pooling_type".into(), MetaValue::Uint32(3)),
                ("qwen35.classifier.num_labels".into(), MetaValue::Uint32(1)),
                (
                    "tokenizer.chat_template".into(),
                    MetaValue::String("{{ messages[0].content }}".into()),
                ),
                (
                    "tokenizer.ggml.model".into(),
                    MetaValue::String("gpt2".into()),
                ),
                (
                    "tokenizer.ggml.pre".into(),
                    MetaValue::String("qwen35".into()),
                ),
                (
                    "tokenizer.ggml.normalizer.nfc".into(),
                    MetaValue::Bool(true),
                ),
                (
                    "tokenizer.ggml.eos_token_id".into(),
                    MetaValue::Uint32(248_046),
                ),
                (
                    "tokenizer.ggml.padding_token_id".into(),
                    MetaValue::Uint32(248_044),
                ),
            ]);
            let tensors = HashMap::from([(
                "cls.output.weight".into(),
                TensorInfo {
                    name: "cls.output.weight".into(),
                    dims: vec![4096, 1],
                    ggml_type: GGMLType::BF16,
                    offset: 0,
                },
            )]);
            Self { metadata, tensors }
        }
    }

    impl TensorSource for RewardSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.metadata.get(key)
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.tensors.get(name)
        }

        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn reward_contract_accepts_kreflux_markers() {
        validate_reward_contract(&RewardSource::valid()).unwrap();
    }

    #[test]
    fn reward_contract_rejects_nli_head_or_wrong_shape() {
        let mut source = RewardSource::valid();
        source.metadata.insert(
            "qwen35.classifier.task".into(),
            MetaValue::String("nli".into()),
        );
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("scalar_reward"));

        let mut source = RewardSource::valid();
        source.tensors.get_mut("cls.output.weight").unwrap().dims = vec![4096, 3];
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("[4096, 1]"));

        let mut source = RewardSource::valid();
        source
            .tensors
            .get_mut("cls.output.weight")
            .unwrap()
            .ggml_type = GGMLType::Q4K;
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("unquantized"));

        let mut source = RewardSource::valid();
        source
            .metadata
            .insert("qwen35.context_length".into(), MetaValue::Uint32(131_072));
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("qwen35.context_length"));
    }

    #[test]
    fn reward_contract_rejects_tokenizer_drift() {
        let mut source = RewardSource::valid();
        source.metadata.insert(
            "tokenizer.ggml.normalizer.nfc".into(),
            MetaValue::Bool(false),
        );
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("normalizer.nfc"));

        let mut source = RewardSource::valid();
        source.metadata.insert(
            "tokenizer.ggml.eos_token_id".into(),
            MetaValue::Uint32(248_044),
        );
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("EOS token id"));

        let mut source = RewardSource::valid();
        source
            .metadata
            .insert("tokenizer.ggml.bos_token_id".into(), MetaValue::Uint32(1));
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("no BOS"));
    }

    #[test]
    fn reward_contract_rejects_an_lm_head() {
        let mut source = RewardSource::valid();
        source.tensors.insert(
            "output.weight".into(),
            TensorInfo {
                name: "output.weight".into(),
                dims: vec![4096, 248_320],
                ggml_type: GGMLType::BF16,
                offset: 0,
            },
        );
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("output.weight"));
    }

    #[test]
    fn reward_contract_rejects_mtp_metadata() {
        let mut source = RewardSource::valid();
        source
            .metadata
            .insert("qwen35.nextn_predict_layers".into(), MetaValue::Uint32(1));
        assert!(validate_reward_contract(&source)
            .unwrap_err()
            .contains("MTP/nextn"));
    }

    #[test]
    fn reward_truncation_keeps_the_final_response_tokens() {
        let tokens = [1, 2, 3, 4, 5];
        assert_eq!(truncate_left(&tokens, 3), &[3, 4, 5]);
        assert_eq!(truncate_left(&tokens, 8), &tokens);
        assert_eq!(truncation_limit(262_144, None), 4096);
        assert_eq!(truncation_limit(2048, None), 2048);
        assert_eq!(truncation_limit(262_144, Some(0)), 262_144);
        assert_eq!(truncation_limit(262_144, Some(8192)), 8192);
    }

    #[test]
    fn reward_prompt_passes_huggingface_template_flags() {
        let template = JinjaChatTemplate::compile_huggingface(
            "{{ messages[0].role }}={{ messages[0].content }}|{{ messages[1].role }}={{ messages[1].content }}|agp={{ add_generation_prompt }}|think={{ enable_thinking }}",
            "test",
        )
        .unwrap();
        let rendered = template
            .render(
                &[
                    ChatMessage::text("user", "question"),
                    ChatMessage::text("assistant", "answer"),
                ],
                false,
                Some(false),
                &SpecialTokens::default(),
            )
            .unwrap();
        assert_eq!(
            rendered,
            "user=question|assistant=answer|agp=False|think=False"
        );
    }
}
