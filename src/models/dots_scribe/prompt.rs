//! The dots.scribe-mini prompt protocol.
//!
//! `dots.scribe-mini` is a Qwen3-ASR-1.7B fine-tune for *speaker-attributed*
//! transcription, and it was trained with a fixed protocol:
//!
//! * a Chinese system prompt that demands a strict JSON schema;
//! * a Chinese user prompt that spells the schema out;
//! * **TM2S** time markers: the plain text of every even second, inserted
//!   between the audio slots, so the model can place its timestamps;
//! * a JSON answer: `speaker_count` plus a list of segments, each with a
//!   `speaker` label, a `start_s` / `end_s` pair and the text.
//!
//! The prompts below are the upstream's, byte for byte
//! (`studio-dots-ai/dots.scribe` @ `14662d7b`, `src/dots_scribe/prompts/`).
//! They are part of the model's contract: a different wording is a
//! different model behaviour.

/// The upstream's system prompt.
pub const SYSTEM_PROMPT: &str =
    r#"你是一个严格的多说话人语音转写器。你必须遵守输出 schema，并且只能输出合法 JSON。"#;

/// The upstream's user prompt.
pub const USER_PROMPT: &str = r#"请对给定音频执行多说话人语音转写，并严格遵守以下规则：
1. 只输出一个合法 JSON 对象；禁止 Markdown、代码块、解释、前后缀或额外字段。
2. 按每位说话人在音频中的首次可辨识发声顺序编号为 speaker_0、speaker_1、speaker_2……；同一人的编号在整段音频中必须保持一致。
3. 输出对象只能包含 speaker_count 和 segments 两个顶层字段：
   - speaker_count：非负整数，必须等于 segments 中不同 speaker 标签的数量。
   - segments：按时间顺序排列的语音片段列表。列表中的每个元素只能包含 speaker、start_s、end_s、text 四个字段，不得增加 language、confidence、translation 等字段。
4. segments 中每个元素的字段定义：
   - speaker：字符串，格式必须为 speaker_0、speaker_1、speaker_2……。同一说话人在整个音频中始终使用同一个标签。
   - start_s：该片段开始时间，单位为秒，使用数值类型，四舍五入到小数点后两位。
   - end_s：该片段结束时间，单位为秒，使用数值类型，四舍五入到小数点后两位。
   - text：该片段中可辨识的原语言文本，必须为非空字符串。
5. segments 必须按 start_s 升序排列，并满足 0 <= start_s < end_s。不同说话人的同时发声应分别输出为两个元素，时间范围允许重叠；不得为了消除重叠而修改时间戳。
6. 连续出现的同一 speaker 可以保留为多个自然语义片段。不要把不同 speaker 合并到同一个元素，也不要输出空文本片段。
7. text 保留原语言，不翻译；不要猜测听不清的内容。忽略纯音乐、环境噪声、静音和无法辨识的非语音声源。
8. segments 为空时 speaker_count 必须为 0。

正确输出示例：
{"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,"text":"你好，能听见吗？"},{"speaker":"speaker_1","start_s":2.05,"end_s":3.67,"text":"可以，听得见。"},{"speaker":"speaker_0","start_s":4.10,"end_s":5.32,"text":"那我们开始吧。"}]}
<no_think>"#;

/// The audio placeholder the upstream inserts between the time markers.
pub const AUDIO_PAD_TOKEN: &str = "<|audio_pad|>";

/// The upstream's `audio_span`: the audio slots with a whole-second marker
/// every two seconds (the "TM2S" layout).
///
/// Upstream (`dots.scribe.mini`):
///
/// ```python
/// seconds, tail = divmod(frames, 100)
/// slots = 13 * seconds + (tail + 7) // 8
/// step = Decimal(frames) / 100 / slots
/// for second in range(0, seconds + 1, 2):
///     index = int((Decimal(second) / step).to_integral_value(rounding=ROUND_CEILING))
///     if index >= slots:
///         break
///     parts.extend([AUDIO_PAD_TOKEN * (index - previous), str(second)])
///     previous = index
/// parts.append(AUDIO_PAD_TOKEN * (slots - previous))
/// ```
///
/// The decimal step is a rational number, so the marker's slot index is
/// `ceil(second * 100 * slots / frames)` -- an exact integer expression.
/// Upstream's 28-digit decimal division rounds that quotient, but the two
/// agree for every frame count in `1..=200000` (checked against the
/// upstream's own arithmetic; see `tools/oracle/dots_scribe/`).
///
/// Returns the span and the number of audio slots it holds.
pub fn audio_span(frames: usize) -> Result<(String, usize), String> {
    if frames == 0 {
        return Err("dots.scribe needs at least one audio frame".to_string());
    }
    let seconds = frames / 100;
    let tail = frames % 100;
    let slots = 13 * seconds + (tail + 7) / 8;
    if slots == 0 {
        return Err("dots.scribe audio span has no slots".to_string());
    }
    let frames = frames as u64;
    let slots64 = slots as u64;
    let mut span = String::new();
    let mut previous = 0usize;
    let mut second = 0usize;
    loop {
        let numerator = (second as u64) * 100 * slots64;
        let index = numerator.div_ceil(frames) as usize;
        if index >= slots {
            break;
        }
        span.push_str(&AUDIO_PAD_TOKEN.repeat(index - previous));
        span.push_str(&second.to_string());
        previous = index;
        second += 2;
        if second > seconds {
            break;
        }
    }
    span.push_str(&AUDIO_PAD_TOKEN.repeat(slots - previous));
    Ok((span, slots))
}

/// The upstream's chat prompt around the audio span.
pub fn chat_prompt(span: &str) -> String {
    format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n\
         <|im_start|>user\n<|audio_start|>{span}<|audio_end|>{USER_PROMPT}<|im_end|>\n\
         <|im_start|>assistant\n"
    )
}
