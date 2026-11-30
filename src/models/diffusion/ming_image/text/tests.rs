use super::*;

#[test]
fn video_rope_restarts_after_the_temporal_axis() {
    let positions = prompt_positions(267, Some((3..9, [2, 3])), 10..266);
    assert_eq!(
        positions[..10],
        [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [3, 3, 2],
            [3, 3, 3],
            [3, 3, 4],
            [3, 4, 2],
            [3, 4, 3],
            [3, 4, 4],
            [4, 4, 4],
        ],
    );
    assert_eq!(positions[10], [5, 5, -122]);
    assert_eq!(positions[265], [5, 5, 133]);
    assert_eq!(positions[266], [6, 6, 6]);
}

#[test]
fn router_ranks_groups_by_two_experts_and_weights_without_bias() {
    let logits = [0.0; 256];
    let mut bias = [0.0; 256];
    for group in 0..4 {
        bias[group * 32] = 1.0;
        bias[group * 32 + 1] = 1.0;
    }
    bias[128] = 1.5;
    let mut routes = bailing::select_experts(&logits, &bias);
    routes.sort_by_key(|&(id, _)| id);
    assert_eq!(routes.map(|(id, _)| id), [0, 1, 32, 33, 64, 65, 96, 97]);
    assert_eq!(routes.map(|(_, weight)| weight), [0.3125; 8]);
}

#[test]
#[ignore = "requires the released tokenizer.json in RMI_MING_TOKENIZER"]
fn ming_prompt_tokens_match_the_released_processor() {
    let tokenizer = Tokenizer::from_file(std::env::var_os("RMI_MING_TOKENIZER").unwrap()).unwrap();
    let prompt = "小熊 holding a \"WELCOME\" sign.";
    let expected = [
        157151, 90827, 157152, 651, 4929, 82317, 10618, 37862, 311, 198, 198, 14136, 5381, 6350,
        928, 156895, 157151, 39, 116171, 157152, 751, 11734, 10502, 259, 477, 54, 109253, 1, 1710,
        13, 156895, 157151, 8469, 7342, 5468, 157152,
    ];
    let text = PromptTokens::new(&tokenizer, prompt, None).unwrap();
    assert_eq!(text.ids[..text.direct_rows], expected);
    assert_eq!(text.ids[text.direct_rows], IMAGE_START);
    assert_eq!(text.ids[text.queries].len(), QUERY_ROWS);
    assert_eq!(text.ids.last(), Some(&IMAGE_END));

    let editing = PromptTokens::new(&tokenizer, prompt, Some([2, 3])).unwrap();
    let image_tokens = [
        157158, 157157, 157157, 157157, 157157, 157157, 157157, 157159, 198,
    ];
    let expected_edit = [&expected[..20], &image_tokens, &expected[20..]].concat();
    assert_eq!(editing.ids[..editing.direct_rows], expected_edit);
    assert_eq!(editing.reference, Some(21..27));
}
