//! Chat templates preserve interleaved images. Without explicit offsets
//! the projector inserts the attached images before the final user's text.
use super::verify_images_for;
use crate::core::tokenizer::BPETokenizer;
use crate::prompt::jinja::{render_tokens, ChatMessage, JinjaChatTemplate};

pub(crate) struct Turn<'a> {
    pub role: &'a str,
    pub text: &'a str,
    pub image_offsets: Vec<usize>,
    pub has_calls: bool,
}

impl Turn<'_> {
    fn content(&self) -> Result<String, String> {
        if self.text.contains("<image>") {
            return Err("MiniCPM-o reserves <image> for attached images".into());
        }
        if !self.image_offsets.is_empty() && self.role != "user" {
            return Err("MiniCPM-o images require a user message".into());
        }
        let mut content = String::new();
        let mut start = 0;
        for &end in &self.image_offsets {
            content.push_str(
                self.text
                    .get(start..end)
                    .ok_or("invalid image/text content order")?,
            );
            content.push_str("<image>");
            start = end;
        }
        content.push_str(&self.text[start..]);
        Ok(content)
    }
}

pub(crate) fn build_chat_prompt<'a>(
    tokenizer: &BPETokenizer,
    template: Option<&JinjaChatTemplate>,
    turns: impl IntoIterator<Item = Turn<'a>>,
    has_tools: bool,
    thinking: Option<bool>,
) -> Result<Vec<u32>, String> {
    let mut messages = Vec::new();
    let mut images = 0;
    for turn in turns {
        if has_tools || turn.has_calls || turn.role == "tool" {
            return Err("MiniCPM-o image turns cannot include tools".into());
        }
        images += turn.image_offsets.len();
        messages.push(ChatMessage::text(turn.role, &turn.content()?));
    }
    let ids = render_tokens(
        tokenizer,
        template.ok_or("MiniCPM-o requires its chat template")?,
        &messages,
        true,
        Some(thinking.unwrap_or(false)),
    )?;
    let image = tokenizer
        .token_id("<image>")
        .ok_or("MiniCPM-o tokenizer needs <image>")?;
    verify_images_for(&ids, images, image)?;
    Ok(ids)
}

pub(crate) fn single_turn(
    tokenizer: &BPETokenizer,
    template: &JinjaChatTemplate,
    system: Option<&str>,
    prompt: &str,
    thinking: Option<bool>,
) -> Result<Vec<u32>, String> {
    let turns = system
        .into_iter()
        .map(|s| ("system", s))
        .chain([("user", prompt)])
        .map(|(role, text)| Turn {
            role,
            text,
            image_offsets: vec![],
            has_calls: false,
        });
    build_chat_prompt(tokenizer, Some(template), turns, false, thinking)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_offsets_are_ordered_byte_boundaries_in_user_turns() {
        let mut turn = Turn {
            role: "user",
            text: "左右",
            image_offsets: vec![0, 3, 3, 6],
            has_calls: false,
        };
        assert_eq!(turn.content().unwrap(), "<image>左<image><image>右<image>");
        for offsets in [vec![3, 0], vec![1], vec![7]] {
            turn.image_offsets = offsets;
            assert!(turn.content().is_err());
        }
        turn.image_offsets = vec![0];
        turn.role = "assistant";
        assert!(turn.content().is_err());
        turn.role = "user";
        turn.text = "<image>";
        assert!(turn.content().is_err());
    }
}
