//! The dots.scribe protocol's own tests.

use super::prompt::{audio_span, chat_prompt, AUDIO_PAD_TOKEN, SYSTEM_PROMPT, USER_PROMPT};
use super::runtime::explain_decode_error;
use super::schema;

#[test]
fn tm2s_span_matches_the_upstream_layout() {
    // The upstream's own arithmetic (`dots.scribe.mini.audio_span`), pinned:
    // the slot count, the marker's offsets and the span's length.
    let cases: [(usize, usize, usize, Vec<usize>); 6] = [
        (100, 13, 170, vec![0]),
        (250, 33, 431, vec![0, 352]),
        (800, 104, 1356, vec![0, 339, 678, 1017]),
        (1000, 130, 1695, vec![0, 339, 678, 1017, 1356]),
        (
            1600,
            208,
            2715,
            vec![0, 339, 678, 1017, 1356, 1695, 2035, 2375],
        ),
        (
            3000,
            390,
            5095,
            vec![
                0, 339, 678, 1017, 1356, 1695, 2035, 2375, 2715, 3055, 3395, 3735, 4075, 4415, 4755,
            ],
        ),
    ];
    for (frames, slots, length, markers) in cases {
        let (span, span_slots) = audio_span(frames).unwrap();
        assert_eq!(span_slots, slots, "frame count {frames}");
        assert_eq!(span.len(), length, "frame count {frames}");
        assert_eq!(
            span.matches(AUDIO_PAD_TOKEN).count(),
            slots,
            "frame count {frames}"
        );
        // The span is a marker, a pad, a marker, a pad, ... The markers are
        // the even seconds, and they land where the upstream puts them.
        let parts: Vec<&str> = span.split(AUDIO_PAD_TOKEN).collect();
        assert_eq!(parts.len(), slots + 1, "frame count {frames}");
        assert_eq!(parts[parts.len() - 1], "", "frame count {frames}");
        let mut offset = 0usize;
        let mut seen = 0usize;
        for part in &parts {
            if !part.is_empty() {
                assert_eq!(offset, markers[seen], "frame count {frames}");
                assert_eq!(*part, (seen * 2).to_string(), "frame count {frames}");
                seen += 1;
            }
            offset += part.len() + AUDIO_PAD_TOKEN.len();
        }
        assert_eq!(seen, markers.len(), "frame count {frames}");
    }
}

#[test]
fn tm2s_span_starts_with_the_first_second() {
    let (span, slots) = audio_span(1000).unwrap();
    assert!(span.starts_with('0'));
    assert_eq!(slots, 130);
    assert!(span.ends_with(AUDIO_PAD_TOKEN));
}

#[test]
fn tm2s_span_rejects_an_empty_recording() {
    assert!(audio_span(0).is_err());
}

#[test]
fn the_prompt_carries_the_upstream_text() {
    let prompt = chat_prompt("<|audio_pad|>");
    assert!(prompt.starts_with("<|im_start|>system\n"));
    assert!(prompt.contains(SYSTEM_PROMPT));
    assert!(prompt.contains("<|audio_start|>"));
    assert!(prompt.contains(USER_PROMPT));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn a_strict_answer_parses() {
    let raw = r#"{"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,"text":"你好"},{"speaker":"speaker_1","start_s":2.05,"end_s":3.67,"text":"可以"}]}"#;
    let parsed = schema::parse(raw);
    assert!(parsed.strict_json_ok);
    assert_eq!(parsed.speaker_count, 2);
    assert_eq!(parsed.segments.len(), 2);
    assert_eq!(parsed.segments[0].speaker, "speaker_0");
    assert_eq!(parsed.segments[0].start_s, 0.42);
    assert_eq!(parsed.segments[0].end_s, 2.18);
    assert_eq!(parsed.segments[1].text, "可以");
}

#[test]
fn the_answer_tolerates_the_upstreams_repairs() {
    // A fenced answer, an extra key, a wrong count: the upstream repairs
    // them and says so.
    let raw = "```json\n{\"speaker_count\":5,\"segments\":[{\"speaker\":\"speaker_0\",\"start_s\":1.0,\"end_s\":2.0,\"text\":\"hi\"}],\"extra\":1}\n```";
    let parsed = schema::parse(raw);
    assert!(!parsed.strict_json_ok);
    assert_eq!(parsed.speaker_count, 1);
    assert_eq!(parsed.segments.len(), 1);
    assert_eq!(parsed.segments[0].text, "hi");
}

#[test]
fn an_empty_segment_list_is_strict_when_the_count_agrees() {
    let parsed = schema::parse(r#"{"speaker_count":0,"segments":[]}"#);
    assert!(parsed.strict_json_ok);
    assert_eq!(parsed.speaker_count, 0);
    assert!(parsed.segments.is_empty());
}

#[test]
fn a_broken_answer_yields_no_segments() {
    let parsed = schema::parse("not json at all");
    assert!(!parsed.strict_json_ok);
    assert_eq!(parsed.speaker_count, 0);
    assert!(parsed.segments.is_empty());
}

#[test]
fn the_segments_come_out_in_time_order() {
    let raw = r#"{"speaker_count":2,"segments":[{"speaker":"speaker_1","start_s":3.0,"end_s":4.0,"text":"second"},{"speaker":"speaker_0","start_s":1.0,"end_s":2.0,"text":"first"}]}"#;
    let parsed = schema::parse(raw);
    assert!(!parsed.strict_json_ok, "the order was wrong");
    assert_eq!(parsed.segments[0].text, "first");
    assert_eq!(parsed.segments[1].text, "second");
}

#[test]
fn the_timestamps_are_rounded_like_python() {
    // Python's `round` breaks ties to even; the engine has to match it.
    let raw = r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0.125,"end_s":1.005,"text":"x"}]}"#;
    let parsed = schema::parse(raw);
    assert_eq!(parsed.segments[0].start_s, 0.12);
    assert_eq!(parsed.segments[0].end_s, 1.0);
}

#[test]
fn the_json_writer_keeps_the_upstreams_key_order() {
    let parsed = schema::parse(
        r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0.5,"end_s":1.5,"text":"x"}]}"#,
    );
    assert_eq!(
        parsed.to_json(),
        r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0.5,"end_s":1.5,"text":"x"}]}"#
    );
}

#[test]
fn the_device_arena_error_names_the_token_count() {
    // The device's decoder keeps what it can in one arena, and the arena
    // grows with the capacity -- the prompt plus the output budget.  The F16
    // KV cache now lives outside that arena (COMPLETED_NOTES §3.27), but the attention's
    // scores are still in it, and the F32 KV cache is too.  Either way a
    // long output budget can outgrow the card's `maxStorageBufferRange`,
    // and the route has to say which knob moves the failure.
    let error = explain_decode_error(
        "Unsupported shape: Vulkan arena exceeds max_storage_buffer_range",
        22_675,
    );
    assert!(error.contains("22675"), "{error}");
    assert!(error.contains("--max-tokens"), "{error}");
}

#[test]
fn an_ordinary_decode_error_is_left_alone() {
    let error = explain_decode_error("the tokenizer gave up", 42);
    assert_eq!(error, "dots.scribe decode: the tokenizer gave up");
}
