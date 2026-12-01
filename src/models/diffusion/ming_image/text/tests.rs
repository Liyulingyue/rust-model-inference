use super::*;

#[test]
fn packed_text_projection_retains_small_activations() {
    use crate::ops::kernel::{QuantizedTensor, Weight};

    let mut block = [0; 34];
    block[..2].copy_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
    block[3] = 1;
    let weight = Weight::from_quantized(QuantizedTensor::from_bytes(&block, GGMLType::Q8_0, 32, 1));
    let projection = Linear::from_weight(weight, Some(vec![0.125])).unwrap();
    let mut input = [0.0; 32];
    input[0] = 100.0;
    input[1] = 0.0078125;
    let [actual] = project(
        &ComputePool::new(2),
        &mut PreparedRows::new(1, 32),
        [&projection],
        &input,
    )
    .unwrap();
    assert!((actual[0] - 0.1328125).abs() < 1e-6, "{:?}", actual);
}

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
fn direct_projection_matches_pytorch_bf16_fixture() {
    struct Source(Vec<(TensorInfo, Vec<u8>)>);

    impl TensorSource for Source {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.0
                .iter()
                .map(|(info, _)| info)
                .find(|info| info.name == name)
        }

        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            self.0
                .iter()
                .find(|(info, _)| info.name == name)
                .map(|(_, bytes)| bytes.as_slice())
        }
    }

    let f32_tensor = |name: &str, dims, values: &[f32]| {
        (
            TensorInfo {
                name: name.into(),
                dims,
                ggml_type: GGMLType::F32,
                offset: 0,
            },
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )
    };
    let source = Source(vec![
        f32_tensor(
            "proj_directvlm.0.weight",
            vec![4],
            &[1.0064, 0.9168, 1.1226, 0.6817],
        ),
        f32_tensor(
            "proj_directvlm.1.weight",
            vec![4, 3],
            &[
                0.509, 0.962, -0.176, 0.862, -0.188, 0.146, -0.286, 0.161, 1.0176, -0.6823,
                -0.1872, 0.4165,
            ],
        ),
        f32_tensor("proj_directvlm.1.bias", vec![3], &[0.219, 0.0235, -0.1735]),
    ]);
    let f16_source = Source(
        source
            .0
            .iter()
            .map(|(info, bytes)| {
                let mut info = info.clone();
                info.ggml_type = GGMLType::F16;
                let bytes = bytes
                    .chunks_exact(4)
                    .flat_map(|word| {
                        crate::ops::f32_to_f16(f32::from_le_bytes(word.try_into().unwrap()))
                            .to_le_bytes()
                    })
                    .collect();
                (info, bytes)
            })
            .collect(),
    );
    let hidden = [
        0.1875,
        2.125,
        -0.9609375,
        0.5234375,
        -0.48828125,
        0.7578125,
        0.9140625,
        1.03125,
    ];
    // PyTorch 2.9.1 CPU, RMSNorm(eps=1e-5) and Linear in the official BF16 load dtype.
    let f32_expected = [
        2.28125,
        0.5390625,
        -0.83203125,
        1.25,
        0.041_748_047,
        -1.2421875,
    ];
    let f16_expected = [
        2.28125,
        0.5390625,
        -0.83203125,
        1.2421875,
        0.040_527_344,
        -1.2421875,
    ];
    let pool = ComputePool::new(1);
    let mut scratch = PreparedRows::new(2, 4);
    for (stored, expected) in [(&source, f32_expected), (&f16_source, f16_expected)] {
        let kind = stored.0[0].0.ggml_type;
        let source = Bf16Source::conditioning(stored).unwrap();
        let norm = norm_weight(&source, "proj_directvlm.0", 4).unwrap();
        let projection = linear(&source, "proj_directvlm.1", 4, 3, true).unwrap();
        let mut hidden = hidden;
        let actual = project_direct(&pool, &mut scratch, &norm, &projection, &mut hidden).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 0.002,
                "{kind:?}: {actual} vs {expected}"
            );
        }
    }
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
