use super::{
    bf16, linear, norm_weight, normalize, project, round_bf16, Mlp, PromptTokens, HEAD_DIM, HIDDEN,
    IMAGE_PATCH, RMS_EPS,
};
use crate::core::tensor::TensorSource;
use crate::ops::kernel::PreparedRows;
use crate::ops::nn::{load_float_values, Linear};
use crate::ops::{dot_f32, softmax_inplace, vec_add_into, vec_scaled_add_inplace};
use crate::ComputePool;
use std::ops::Range;

const LAYERS: usize = 20;
const VOCAB: usize = 157184;
const HEADS: usize = 16;
const KV_HEADS: usize = 4;
const QUERY_WIDTH: usize = HEADS * HEAD_DIM;
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
const QKV_WIDTH: usize = QUERY_WIDTH + 2 * KV_WIDTH;
const ROTARY_PAIRS: usize = 32;
const DENSE_FFN: usize = 5120;
const EXPERT_FFN: usize = 512;
const GROUPS: usize = 8;
const GROUP_WIDTH: usize = 32;
const EXPERTS: usize = GROUPS * GROUP_WIDTH;
const TOP_GROUPS: usize = 4;
const TOP_EXPERTS: usize = 8;
const ROUTE_SCALE: f32 = 2.5;

pub(super) struct Bailing<'a> {
    embeddings: Linear<'a>,
    layers: Vec<Layer<'a>>,
    norm: Vec<f32>,
}

impl<'a> Bailing<'a> {
    pub(super) fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        Ok(Self {
            embeddings: linear(source, "model.model.word_embeddings", HIDDEN, VOCAB, false)?,
            layers: (0..LAYERS)
                .map(|index| Layer::load(source, index))
                .collect::<Result<_, _>>()?,
            norm: norm_weight(source, "model.model.norm", HIDDEN)?,
        })
    }

    pub(super) fn embeddings(
        &self,
        ids: &[u32],
        reference: Option<(Range<usize>, &[f32])>,
        queries: &Range<usize>,
        query_values: &[f32],
    ) -> Result<Vec<f32>, String> {
        let mut input = vec![0.0; ids.len() * HIDDEN];
        for (&id, row) in ids.iter().zip(input.chunks_exact_mut(HIDDEN)) {
            if id != IMAGE_PATCH {
                self.embeddings.embedding_lookup(id, row)?;
            }
        }
        if let Some((span, source)) = reference {
            input[span.start * HIDDEN..span.end * HIDDEN].copy_from_slice(source);
        }
        input[queries.start * HIDDEN..queries.end * HIDDEN].copy_from_slice(query_values);
        round_bf16(&mut input);
        Ok(input)
    }

    pub(super) fn encode(
        &self,
        pool: &ComputePool,
        scratch: &mut PreparedRows,
        tokens: &PromptTokens,
        hidden: &mut [f32],
    ) -> Result<Vec<f32>, String> {
        let rope = rotary_table(&tokens.positions);
        let mut direct = vec![0.0; tokens.direct_rows * super::DIRECT_IN];
        for (index, layer) in self.layers.iter().enumerate() {
            layer.forward(pool, scratch, &tokens.ids, &rope, hidden, index)?;
            match index + 1 {
                5 => copy_direct_hidden(&mut direct, hidden, 0),
                12 => copy_direct_hidden(&mut direct, hidden, 1),
                _ => (),
            }
            #[cfg(feature = "parity-trace")]
            if index + 1 < LAYERS && super::super::trace_enabled() {
                super::super::trace(
                    &format!("text_mllm_h{}", index + 1),
                    hidden,
                    &[tokens.ids.len(), HIDDEN],
                )?;
            }
        }
        normalize(hidden, &self.norm, RMS_EPS);
        copy_direct_hidden(&mut direct, hidden, 2);
        #[cfg(feature = "parity-trace")]
        super::super::trace("text_mllm_h20", hidden, &[tokens.ids.len(), HIDDEN])?;
        Ok(direct)
    }
}

fn copy_direct_hidden(direct: &mut [f32], hidden: &[f32], slot: usize) {
    for (target, source) in direct
        .chunks_exact_mut(super::DIRECT_IN)
        .zip(hidden.chunks_exact(HIDDEN))
    {
        target[slot * HIDDEN..(slot + 1) * HIDDEN].copy_from_slice(source);
    }
}

struct Layer<'a> {
    input_norm: Vec<f32>,
    qkv: Linear<'a>,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    attention_out: Linear<'a>,
    post_norm: Vec<f32>,
    mlp: FeedForward<'a>,
}

enum FeedForward<'a> {
    Dense(Mlp<'a>),
    Mixture(Box<Mixture<'a>>),
}

impl<'a> Layer<'a> {
    fn load(source: &'a dyn TensorSource, index: usize) -> Result<Self, String> {
        let prefix = format!("model.model.layers.{index}");
        let attention = format!("{prefix}.attention");
        let mlp = format!("{prefix}.mlp");
        Ok(Self {
            input_norm: norm_weight(source, &format!("{prefix}.input_layernorm"), HIDDEN)?,
            qkv: linear(
                source,
                &format!("{attention}.query_key_value"),
                HIDDEN,
                QKV_WIDTH,
                false,
            )?,
            query_norm: norm_weight(source, &format!("{attention}.q_norm"), HEAD_DIM)?,
            key_norm: norm_weight(source, &format!("{attention}.k_norm"), HEAD_DIM)?,
            attention_out: linear(
                source,
                &format!("{attention}.dense"),
                QUERY_WIDTH,
                HIDDEN,
                false,
            )?,
            post_norm: norm_weight(
                source,
                &format!("{prefix}.post_attention_layernorm"),
                HIDDEN,
            )?,
            mlp: if index == 0 {
                FeedForward::Dense(Mlp::load(source, &mlp, HIDDEN, DENSE_FFN)?)
            } else {
                FeedForward::Mixture(Box::new(Mixture::load(source, &mlp)?))
            },
        })
    }

    fn forward(
        &self,
        pool: &ComputePool,
        scratch: &mut PreparedRows,
        ids: &[u32],
        rope: &[[(f32, f32); ROTARY_PAIRS]],
        hidden: &mut [f32],
        layer_index: usize,
    ) -> Result<(), String> {
        let mut norm = hidden.to_vec();
        normalize(&mut norm, &self.input_norm, RMS_EPS);
        let [mut qkv] = project(pool, scratch, [&self.qkv], &norm)?;
        round_bf16(&mut qkv);
        let scale = (HEAD_DIM as f32).sqrt().recip();
        for (row, angles) in qkv.chunks_exact_mut(QKV_WIDTH).zip(rope) {
            let (query, kv) = row.split_at_mut(QUERY_WIDTH);
            let key = &mut kv[..KV_WIDTH];
            normalize(query, &self.query_norm, RMS_EPS);
            normalize(key, &self.key_norm, RMS_EPS);
            for head in query
                .chunks_exact_mut(HEAD_DIM)
                .chain(key.chunks_exact_mut(HEAD_DIM))
            {
                apply_rotary(head, angles);
            }
            for value in query {
                *value = bf16(*value * scale);
            }
        }
        let attention = eager_attention(pool, &qkv, ids.len());
        let [mut attention] = project(pool, scratch, [&self.attention_out], &attention)?;
        round_bf16(&mut attention);
        vec_add_into(&attention, hidden);
        round_bf16(hidden);

        norm.copy_from_slice(hidden);
        normalize(&mut norm, &self.post_norm, RMS_EPS);
        let feed_forward = match &self.mlp {
            FeedForward::Dense(mlp) => mlp.forward(pool, scratch, &norm)?,
            FeedForward::Mixture(mlp) => mlp.forward(pool, scratch, &norm, ids, layer_index)?,
        };
        vec_add_into(&feed_forward, hidden);
        round_bf16(hidden);
        Ok(())
    }
}

fn rotary_table(positions: &[[i32; 3]]) -> Vec<[(f32, f32); ROTARY_PAIRS]> {
    let inv_freq: [f32; ROTARY_PAIRS] =
        std::array::from_fn(|pair| 600_000.0f32.powf(pair as f32 / ROTARY_PAIRS as f32).recip());
    positions
        .iter()
        .map(|position| {
            std::array::from_fn(|pair| {
                // video_rope alternates height and width for 24 pairs, then uses time for 8.
                let axis = if pair < 24 { 1 + pair % 2 } else { 0 };
                let (sin, cos) = (position[axis] as f32 * inv_freq[pair]).sin_cos();
                (bf16(cos), bf16(sin))
            })
        })
        .collect()
}

fn apply_rotary(head: &mut [f32], angles: &[(f32, f32); ROTARY_PAIRS]) {
    let (first, second) = head[..2 * ROTARY_PAIRS].split_at_mut(ROTARY_PAIRS);
    for ((a, b), &(cos, sin)) in first.iter_mut().zip(second).zip(angles) {
        let old_a = *a;
        *a = bf16(bf16(old_a * cos) - bf16(*b * sin));
        *b = bf16(bf16(*b * cos) + bf16(old_a * sin));
    }
}

fn eager_attention(pool: &ComputePool, qkv: &[f32], rows: usize) -> Vec<f32> {
    let mut output = vec![0.0; rows * QUERY_WIDTH];
    let address = output.as_mut_ptr() as usize;
    pool.compute(|worker, workers| {
        let start = rows * worker / workers;
        let end = rows * (worker + 1) / workers;
        // The output is held by this call and each worker owns distinct query rows.
        let output = unsafe {
            std::slice::from_raw_parts_mut(
                (address as *mut f32).add(start * QUERY_WIDTH),
                (end - start) * QUERY_WIDTH,
            )
        };
        let mut scores = vec![0.0; end];
        for (i, output_row) in output.chunks_exact_mut(QUERY_WIDTH).enumerate() {
            let row = start + i;
            let visible = 0..row + 1;
            let query = &qkv[row * QKV_WIDTH..row * QKV_WIDTH + QUERY_WIDTH];
            let scores = &mut scores[visible.clone()];
            for (head, (query, output_head)) in query
                .chunks_exact(HEAD_DIM)
                .zip(output_row.chunks_exact_mut(HEAD_DIM))
                .enumerate()
            {
                let key_offset = QUERY_WIDTH + (head / (HEADS / KV_HEADS)) * HEAD_DIM;
                let value_offset = key_offset + KV_WIDTH;
                for (key_row, score) in visible.clone().zip(scores.iter_mut()) {
                    let start = key_row * QKV_WIDTH + key_offset;
                    *score = bf16(dot_f32(query, &qkv[start..start + HEAD_DIM], HEAD_DIM));
                }
                softmax_inplace(scores);
                round_bf16(scores);
                for (key_row, &probability) in visible.clone().zip(scores.iter()) {
                    let start = key_row * QKV_WIDTH + value_offset;
                    vec_scaled_add_inplace(probability, &qkv[start..start + HEAD_DIM], output_head);
                }
                round_bf16(output_head);
            }
        }
    });
    output
}

struct Router<'a> {
    weight: Linear<'a>,
    expert_bias: Vec<f32>,
}

impl<'a> Router<'a> {
    fn load(source: &'a dyn TensorSource, name: &str) -> Result<Self, String> {
        Ok(Self {
            weight: linear(source, name, HIDDEN, EXPERTS, false)?,
            expert_bias: load_float_values(
                source,
                &format!("{name}.expert_bias"),
                &[EXPERTS as u64],
            )?,
        })
    }
}

struct Mixture<'a> {
    text: Router<'a>,
    image: Router<'a>,
    experts: Vec<Mlp<'a>>,
    shared: Mlp<'a>,
}

impl<'a> Mixture<'a> {
    fn load(source: &'a dyn TensorSource, name: &str) -> Result<Self, String> {
        Ok(Self {
            text: Router::load(source, &format!("{name}.gate"))?,
            image: Router::load(source, &format!("{name}.image_gate"))?,
            experts: (0..EXPERTS)
                .map(|i| Mlp::load(source, &format!("{name}.experts.{i}"), HIDDEN, EXPERT_FFN))
                .collect::<Result<_, _>>()?,
            shared: Mlp::load(
                source,
                &format!("{name}.shared_experts"),
                HIDDEN,
                EXPERT_FFN,
            )?,
        })
    }

    fn forward(
        &self,
        pool: &ComputePool,
        scratch: &mut PreparedRows,
        input: &[f32],
        ids: &[u32],
        layer_index: usize,
    ) -> Result<Vec<f32>, String> {
        let [text, image] = project(
            pool,
            scratch,
            [&self.text.weight, &self.image.weight],
            input,
        )?;
        if super::super::trace_enabled() {
            let prefix = format!("text_mllm_layer{layer_index}");
            super::super::trace(
                &format!("{prefix}.router_input"),
                input,
                &[ids.len(), HIDDEN],
            )?;
            trace_experts(&format!("{prefix}.gate"), &text, &self.text.expert_bias)?;
            trace_experts(
                &format!("{prefix}.image_gate"),
                &image,
                &self.image.expert_bias,
            )?;
        }
        let mut routes = vec![Vec::new(); EXPERTS];
        for (row, &id) in ids.iter().enumerate() {
            let (logits, bias) = if id == IMAGE_PATCH {
                (&image, &self.image.expert_bias)
            } else {
                (&text, &self.text.expert_bias)
            };
            for (expert, weight) in
                select_experts(&logits[row * EXPERTS..(row + 1) * EXPERTS], bias)
            {
                routes[expert].push((row, weight));
            }
        }

        let mut routed = vec![0.0; input.len()];
        let mut batch = Vec::new();
        for (expert, assignments) in self
            .experts
            .iter()
            .zip(routes.iter())
            .filter(|(_, a)| !a.is_empty())
        {
            batch.clear();
            for &(row, _) in assignments {
                batch.extend_from_slice(&input[row * HIDDEN..(row + 1) * HIDDEN]);
            }
            let results = expert.forward(pool, scratch, &batch)?;
            for (output, &(row, weight)) in results.chunks_exact(HIDDEN).zip(assignments) {
                for (value, sum) in output
                    .iter()
                    .zip(&mut routed[row * HIDDEN..(row + 1) * HIDDEN])
                {
                    *sum += weight * value;
                }
            }
        }
        round_bf16(&mut routed);
        vec_add_into(&self.shared.forward(pool, scratch, input)?, &mut routed);
        round_bf16(&mut routed);
        Ok(routed)
    }
}

fn trace_experts(prefix: &str, logits: &[f32], bias: &[f32]) -> Result<(), String> {
    let rows = logits.len() / EXPERTS;
    let mut rounded = logits.to_vec();
    round_bf16(&mut rounded);
    let mut selected = Vec::with_capacity(rows * TOP_EXPERTS);
    let mut weights = Vec::with_capacity(rows * TOP_EXPERTS);
    for row in rounded.chunks_exact(EXPERTS) {
        let mut routes = select_experts(row, bias);
        routes.sort_unstable_by_key(|&(expert, _)| expert);
        selected.extend(routes.iter().map(|&(expert, _)| expert as u32));
        weights.extend(routes.iter().map(|&(_, weight)| weight));
    }
    super::super::trace(&format!("{prefix}_logits"), &rounded, &[rows, EXPERTS])?;
    super::super::trace_u32(
        &format!("{prefix}_indices_sorted"),
        &selected,
        &[rows, TOP_EXPERTS],
    )?;
    super::super::trace(
        &format!("{prefix}_weights_sorted"),
        &weights,
        &[rows, TOP_EXPERTS],
    )
}

pub(super) fn select_experts(logits: &[f32], bias: &[f32]) -> [(usize, f32); TOP_EXPERTS] {
    let scores: [f32; EXPERTS] =
        std::array::from_fn(|i| bf16(1.0 / (1.0 + (-bf16(logits[i])).exp())));
    let adjusted: [f32; EXPERTS] = std::array::from_fn(|i| bf16(scores[i] + bias[i]));
    let group_scores: [f32; GROUPS] = std::array::from_fn(|group| {
        let mut best = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        for &score in &adjusted[group * GROUP_WIDTH..(group + 1) * GROUP_WIDTH] {
            if score > best {
                second = best;
                best = score;
            } else if score > second {
                second = score;
            }
        }
        best + second
    });
    let higher =
        |scores: &[f32], a: usize, b: usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
    let mut groups: [usize; GROUPS] = std::array::from_fn(|i| i);
    groups.select_nth_unstable_by(TOP_GROUPS, |&a, &b| higher(&group_scores, a, b));
    let mut candidates: [usize; TOP_GROUPS * GROUP_WIDTH] =
        std::array::from_fn(|i| groups[i / GROUP_WIDTH] * GROUP_WIDTH + i % GROUP_WIDTH);
    candidates.select_nth_unstable_by(TOP_EXPERTS, |&a, &b| higher(&adjusted, a, b));
    let denom = candidates[..TOP_EXPERTS]
        .iter()
        .map(|&id| scores[id])
        .sum::<f32>()
        + 1e-20;
    std::array::from_fn(|i| {
        let id = candidates[i];
        (id, scores[id] / denom * ROUTE_SCALE)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "parity-trace")]
    #[test]
    #[ignore = "requires the released Ming Image weights and official Bailing layer traces"]
    fn same_input_bailing_layer_matches_the_oracle() {
        use crate::app::read_f32_file;
        use crate::compute::ComputePolicy;
        use crate::models::diffusion::ming_image::{source::Sources, tests::assert_tensor_close};
        use std::{env, fs, path::PathBuf};

        let path = |name| PathBuf::from(env::var_os(name).expect(name));
        let model = path("RMI_MING_MODEL");
        let oracle = path("RMI_MING_ORACLE_TEXT");
        let layer = env::var("RMI_MING_TEXT_LAYER")
            .expect("RMI_MING_TEXT_LAYER")
            .parse::<usize>()
            .unwrap();
        assert!(
            (1..=LAYERS).contains(&layer),
            "invalid Bailing layer {layer}"
        );
        let read = |name: &str| read_f32_file(&oracle.join(format!("{name}.f32"))).unwrap();

        let tokens = fs::read(oracle.join("text_token_ids.u32")).unwrap();
        let token_words = tokens.chunks_exact(4);
        assert!(!tokens.is_empty() && token_words.remainder().is_empty());
        let ids: Vec<u32> = token_words
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let positions = read("text_position_ids");
        assert_eq!(positions.len(), ids.len() * 3);
        let positions: Vec<[i32; 3]> = positions
            .chunks_exact(3)
            .map(|row| {
                std::array::from_fn(|axis| {
                    let position = row[axis] as i32;
                    assert_eq!(row[axis], position as f32);
                    position
                })
            })
            .collect();
        let input_name = if layer == 1 {
            "text_mllm_embeddings".to_owned()
        } else {
            format!("text_mllm_h{}", layer - 1)
        };
        let output_name = format!("text_mllm_h{layer}");
        let mut hidden = read(&input_name);
        let expected = read(&output_name);
        assert_eq!(hidden.len(), ids.len() * HIDDEN);
        assert_eq!(expected.len(), hidden.len());

        let (sources, _) = Sources::open(&model, None).unwrap();
        let mllm = &sources.mllm;
        let block = Layer::load(mllm, layer - 1).unwrap();
        let _scope = ComputePolicy::Cpu.configure_cli().unwrap();
        let pool = ComputePool::new(8);
        let mut scratch = PreparedRows::new(ids.len(), DENSE_FFN);
        block
            .forward(
                &pool,
                &mut scratch,
                &ids,
                &rotary_table(&positions),
                &mut hidden,
                layer - 1,
            )
            .unwrap();
        if layer == LAYERS {
            let weight = norm_weight(mllm, "model.model.norm", HIDDEN).unwrap();
            normalize(&mut hidden, &weight, RMS_EPS);
        }
        super::super::super::trace(&output_name, &hidden, &[ids.len(), HIDDEN]).unwrap();
        eprintln!("Bailing {output_name} from official {input_name}");
        assert_tensor_close(&hidden, &expected, 0.999, 0.05);
    }

    #[test]
    fn bailing_eager_attention_groups_heads_and_is_causal() {
        let mut qkv = vec![0.0; 2 * QKV_WIDTH];
        for (row, values) in qkv.chunks_exact_mut(QKV_WIDTH).enumerate() {
            for (head, values) in values[QUERY_WIDTH + KV_WIDTH..]
                .chunks_exact_mut(HEAD_DIM)
                .enumerate()
            {
                values.fill((2 * row + 2 * head) as f32);
            }
        }
        let attended = eager_attention(&ComputePool::new(2), &qkv, 2);
        for (row, output) in attended.chunks_exact(QUERY_WIDTH).enumerate() {
            for (head, values) in output.chunks_exact(HEAD_DIM).enumerate() {
                let kv_head = head / (HEADS / KV_HEADS);
                assert!(values.iter().all(|&x| x == (row + 2 * kv_head) as f32));
            }
        }
    }
}
