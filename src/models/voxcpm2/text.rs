use tokenizers::{AddedToken, Tokenizer};

pub(super) const AUDIO_START: u32 = 101;
pub(super) const REF_START: u32 = 103;
pub(super) const REF_END: u32 = 104;

// LlamaTokenizerFast loads these from tokenizer_config.json. The two
// audio_prompt aliases are tokenizer-only IDs outside the embedding table.
// Keep the literal names separate from the numeric reference delimiters.
const EXTRA_SPECIALS: [(u32, &str); 12] = [
    (101, "<|audio_start|>"),
    (102, "<|audio_end|>"),
    (105, "<|background|>"),
    (106, "<|/background|>"),
    (107, "<|characters|>"),
    (108, "<|/characters|>"),
    (109, "<|speaker_id|>"),
    (110, "<|/speaker_id|>"),
    (111, "<|span|>"),
    (112, "<|/span|>"),
    (73448, "<|audio_prompt_start|>"),
    (73449, "<|audio_prompt_end|>"),
];

pub(super) struct Text(Tokenizer);

impl Text {
    pub(super) fn load(json: &str, config: &str, vocab: usize) -> Result<Self, String> {
        let config: serde_json::Value = serde_json::from_str(config)
            .map_err(|e| format!("Invalid VoxCPM2 tokenizer config: {e}"))?;
        let specials = config["added_tokens_decoder"]
            .as_object()
            .ok_or("VoxCPM2 requires added_tokens_decoder")?;
        if specials.len() != 23 {
            return Err("Unexpected VoxCPM2 added token count".into());
        }
        let mut tokenizer = Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| format!("Invalid VoxCPM2 tokenizer: {e}"))?;
        tokenizer
            .add_special_tokens(
                EXTRA_SPECIALS.map(|(_, token)| AddedToken::from(token, true).normalized(false)),
            )
            .map_err(|e| format!("Invalid VoxCPM2 special tokens: {e}"))?;
        let registered = tokenizer.get_added_tokens_decoder();
        if registered.len() != specials.len() {
            return Err("Invalid VoxCPM2 added tokens in tokenizer.json".into());
        }
        for (id, token) in EXTRA_SPECIALS.into_iter().chain([
            (0, "<unk>"),
            (1, "<s>"),
            (2, "</s>"),
            (73440, "<|im_end|>"),
            (73441, "<|im_start|>"),
            (73442, "<|tool_call|>"),
            (73443, "<|execute_start|>"),
            (73444, "<|execute_end|>"),
            (73445, "<|fim_prefix|>"),
            (73446, "<|fim_middle|>"),
            (73447, "<|fim_suffix|>"),
        ]) {
            let config_id = match id {
                73448 => REF_START,
                73449 => REF_END,
                _ => id,
            };
            let valid = specials.get(&config_id.to_string()).is_some_and(|entry| {
                entry["content"] == token
                    && entry["special"] == true
                    && ["lstrip", "rstrip", "normalized", "single_word"]
                        .iter()
                        .all(|key| entry[*key] == false)
            });
            if !valid
                || tokenizer.token_to_id(token) != Some(id)
                || registered.get(&id) != Some(&AddedToken::from(token, true).normalized(false))
            {
                return Err(format!(
                    "Invalid VoxCPM2 tokenizer ID for {token}: expected {id}"
                ));
            }
        }
        if vocab != 73448
            || tokenizer.get_vocab_size(true) != vocab + 2
            || tokenizer.token_to_id("<|ref_audio_start|>") != Some(REF_START)
            || tokenizer.token_to_id("<|ref_audio_end|>") != Some(REF_END)
            || tokenizer.get_truncation().is_some()
            || tokenizer.get_padding().is_some()
        {
            return Err("Invalid VoxCPM2 tokenizer vocabulary size".into());
        }
        Ok(Self(tokenizer))
    }

    pub(super) fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        // The official model calls tokenize(), then converts tokens to IDs.
        // Thus the tokenizer.json BOS post-processor is skipped.
        let encoding = self.0.encode(text, false).map_err(|e| e.to_string())?;
        let mut result = Vec::with_capacity(encoding.len());
        for (piece, &id) in encoding.get_tokens().iter().zip(encoding.get_ids()) {
            // The wrapper strips the SentencePiece marker for checking the
            // vocabulary, and emits one token per basic CJK character.
            let clean = piece.replace('▁', "");
            if clean.chars().count() >= 2
                && clean
                    .chars()
                    .all(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
                && self.0.token_to_id(&clean).is_some()
            {
                for c in clean.chars() {
                    let id = self.0.token_to_id(&c.to_string()).ok_or_else(|| {
                        format!("VoxCPM2 tokenizer cannot split {piece:?}: missing Han token {c:?}")
                    })?;
                    result.push(id);
                }
            } else {
                result.push(id);
            }
        }
        Ok(result)
    }
}

/// Match the public OpenBMB pipeline's Unicode whitespace collapse.
/// Preserve one leading or trailing space, since these affect BPE.
pub(super) fn normalize(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut space = false;
    for c in input.chars() {
        if c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) {
            if !space {
                output.push(' ');
            }
            space = true;
        } else {
            output.push(c);
            space = false;
        }
    }
    output
}

#[test]
#[ignore = "requires VOXCPM2_CHECKPOINT pointing to the released tokenizer"]
fn tokenizer_matches_openbmb_unicode_and_control_sequences() {
    let root = std::path::PathBuf::from(std::env::var_os("VOXCPM2_CHECKPOINT").unwrap());
    let json = std::fs::read_to_string(root.join("tokenizer.json")).unwrap();
    let config = std::fs::read_to_string(root.join("tokenizer_config.json")).unwrap();
    let text = Text::load(&json, &config, 73448).unwrap();
    let fixtures: std::collections::HashMap<String, Vec<u32>> =
        serde_json::from_str(include_str!("../../../tools/oracle/voxcpm2/tokens.json")).unwrap();
    for (input, ids) in fixtures {
        assert_eq!(text.encode(&input).unwrap(), ids, "{input:?}");
    }
    assert!(Text::load(&json, &config.replace("<|speaker_id|>", "<|other|>"), 73448).is_err());
}

#[test]
fn han_split_reports_a_missing_character_token() {
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab([("你好".into(), 0), ("你".into(), 1)].into_iter().collect())
        .build()
        .unwrap();
    let text = Text(Tokenizer::new(model));
    let error = text.encode("你好").unwrap_err();
    assert!(error.contains("missing Han token '好'"), "{error}");
}
