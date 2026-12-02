//! Bailing MoE prompt conditioning and the bidirectional Qwen2 connector.

mod bailing;

use super::source::linear;
use super::{Condition, GenerateError};
use crate::compute::linear::{LinearBinding, LinearMode};
use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
use crate::ops::kernel::PreparedRows;
use crate::ops::nn::{attention_online, load_float_values, AttentionSpec, Linear};
use crate::ops::{
    bf16_round_inplace, bf16_to_f32, f16_to_f32, f32_to_bf16, rms_unit_inplace, rope_neox_inplace,
    silu_inplace, vec_add_into, vec_mul_inplace,
};
use crate::ComputePool;
use bailing::Bailing;
use std::{collections::HashMap, ops::Range};
use tokenizers::Tokenizer;

const HIDDEN: usize = 2048;
const HEAD_DIM: usize = 128;
const QUERY_ROWS: usize = 256;
const DIRECT_IN: usize = HIDDEN * 3;
const DIRECT_OUT: usize = 3840;
const CONNECTOR_OUT: usize = 2560;
const CONNECTOR_HIDDEN: usize = 1536;
const CONNECTOR_FFN: usize = 8960;
const CONNECTOR_HEADS: usize = 12;
const CONNECTOR_KV_HEADS: usize = 2;
pub(super) const CONNECTOR_LAYERS: usize = 28;
const RMS_EPS: f32 = 1e-6;
const MAX_ROWS: usize = 32768;

const ROLE_END: &str = "<|role_end|>";
const IMAGE_START: u32 = 157158;
const IMAGE_PATCH: u32 = 157157;
const IMAGE_END: u32 = 157159;
const VIDEO_PATCH: u32 = 157175;

// The official BF16 loader casts the connector and conditioning projection parameters.
struct Bf16Source<'a> {
    inner: &'a dyn TensorSource,
    packed: HashMap<String, (TensorInfo, Vec<u16>)>,
}

impl<'a> Bf16Source<'a> {
    fn new(
        inner: &'a dyn TensorSource,
        names: impl IntoIterator<Item = String>,
    ) -> Result<Self, String> {
        let mut packed = HashMap::new();
        for name in names {
            let Some(info) = inner
                .tensor_info(&name)
                .filter(|info| matches!(info.ggml_type, GGMLType::F32 | GGMLType::F16))
            else {
                continue;
            };
            let bytes = inner
                .tensor_slice(&name)
                .ok_or_else(|| format!("Missing {name} data"))?;
            if Some(bytes.len() as u64) != info.checked_nbytes() {
                return Err(format!("Invalid {name} byte size"));
            }
            let cast = |value| f32_to_bf16(value).to_le();
            let values = if info.ggml_type == GGMLType::F32 {
                bytes
                    .chunks_exact(4)
                    .map(|word| cast(f32::from_le_bytes(word.try_into().unwrap())))
                    .collect()
            } else {
                bytes
                    .chunks_exact(2)
                    .map(|word| cast(f16_to_f32(u16::from_le_bytes(word.try_into().unwrap()))))
                    .collect()
            };
            let mut info = info.clone();
            info.ggml_type = GGMLType::BF16;
            packed.insert(name, (info, values));
        }
        Ok(Self { inner, packed })
    }

    fn connector(inner: &'a dyn TensorSource) -> Result<Self, String> {
        let layers = (0..CONNECTOR_LAYERS).flat_map(|i| {
            [
                "input_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.q_proj.bias",
                "self_attn.k_proj.weight",
                "self_attn.k_proj.bias",
                "self_attn.v_proj.weight",
                "self_attn.v_proj.bias",
                "self_attn.o_proj.weight",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ]
            .into_iter()
            .map(move |suffix| format!("model.layers.{i}.{suffix}"))
        });
        Self::new(inner, layers.chain(["model.norm.weight".into()]))
    }

    fn conditioning(inner: &'a dyn TensorSource) -> Result<Self, String> {
        Self::new(
            inner,
            [
                "proj_directvlm.0.weight",
                "proj_directvlm.1.weight",
                "proj_directvlm.1.bias",
                "proj_in.weight",
                "proj_in.bias",
                "proj_out.weight",
                "proj_out.bias",
            ]
            .map(String::from),
        )
    }
}

impl TensorSource for Bf16Source<'_> {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.inner.metadata(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.packed
            .get(name)
            .map(|(info, _)| info)
            .or_else(|| self.inner.tensor_info(name))
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.packed
            .get(name)
            .map(|(_, values)| bytemuck::cast_slice(values))
            .or_else(|| self.inner.tensor_slice(name))
    }
}

pub(super) struct TextConditioner<'a> {
    bailing: Bailing<'a>,
    queries: Vec<f32>,
    direct_norm: Vec<f32>,
    direct_projection: Linear<'a>,
    connector_in: Linear<'a>,
    connector: Vec<ConnectorLayer<'a>>,
    connector_norm: Vec<f32>,
    connector_out: Linear<'a>,
}

impl<'a> TextConditioner<'a> {
    pub(super) fn load(
        mllm: &'a dyn TensorSource,
        connector: &'a dyn TensorSource,
        mlp: &'a dyn TensorSource,
        tokenizer: &Tokenizer,
    ) -> Result<Self, String> {
        for (token, expected) in [
            (ROLE_END, 156895),
            ("<role>", 157151),
            ("</role>", 157152),
            ("<image>", IMAGE_START),
            ("<imagePatch>", IMAGE_PATCH),
            ("</image>", IMAGE_END),
            ("<framePatch>", VIDEO_PATCH),
        ] {
            if tokenizer.token_to_id(token) != Some(expected) {
                return Err(format!("Ming tokenizer requires {token} at ID {expected}"));
            }
        }
        Ok(Self {
            bailing: Bailing::load(mllm)?,
            queries: load_float_values(
                mlp,
                "query_tokens_dict.16x16",
                &[HIDDEN as u64, QUERY_ROWS as u64],
            )?,
            direct_norm: norm_weight(mlp, "proj_directvlm.0", DIRECT_IN)?,
            direct_projection: linear(mlp, "proj_directvlm.1", DIRECT_IN, DIRECT_OUT, true)?,
            connector_in: linear(mlp, "proj_in", HIDDEN, CONNECTOR_HIDDEN, true)?,
            connector: (0..CONNECTOR_LAYERS)
                .map(|index| ConnectorLayer::load(connector, index))
                .collect::<Result<_, _>>()?,
            connector_norm: norm_weight(connector, "model.norm", CONNECTOR_HIDDEN)?,
            connector_out: linear(mlp, "proj_out", CONNECTOR_HIDDEN, CONNECTOR_OUT, true)?,
        })
    }

    pub(super) fn with_bf16_conditioning<T>(
        mllm: &'a dyn TensorSource,
        connector: &dyn TensorSource,
        mlp: &dyn TensorSource,
        tokenizer: &Tokenizer,
        run: impl FnOnce(&TextConditioner<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        let connector = Bf16Source::connector(connector)?;
        let mlp = Bf16Source::conditioning(mlp)?;
        let text = TextConditioner::load(mllm, &connector, &mlp, tokenizer)?;
        run(&text)
    }

    pub(super) fn encode(
        &self,
        pool: &ComputePool,
        tokens: &PromptTokens,
        reference: Option<&[f32]>,
    ) -> Result<Condition, String> {
        let rows = tokens.ids.len();
        #[cfg(feature = "parity-trace")]
        {
            super::trace_u32("text_token_ids", &tokens.ids, &[rows])?;
            let positions: Vec<f32> = tokens
                .positions
                .iter()
                .flatten()
                .map(|&p| p as f32)
                .collect();
            super::trace("text_position_ids", &positions, &[rows, 3])?;
        }
        let vision = match (reference, &tokens.reference) {
            (Some(values), Some(span)) if values.len() == span.len() * HIDDEN => {
                Some((span.clone(), values))
            }
            (None, None) => None,
            _ => return Err("Ming reference values must match the projected vision grid".into()),
        };
        let mut hidden =
            self.bailing
                .embeddings(&tokens.ids, vision, &tokens.queries, &self.queries)?;
        #[cfg(feature = "parity-trace")]
        super::trace("text_mllm_embeddings", &hidden, &[rows, HIDDEN])?;

        let mut scratch = PreparedRows::new(rows, CONNECTOR_FFN);
        let mut direct = self
            .bailing
            .encode(pool, &mut scratch, tokens, &mut hidden)?;
        let direct = project_direct(
            pool,
            &mut scratch,
            &self.direct_norm,
            &self.direct_projection,
            &mut direct,
        )?;
        #[cfg(feature = "parity-trace")]
        super::trace("text_direct", &direct, &[tokens.direct_rows, DIRECT_OUT])?;

        let queries = &hidden[tokens.queries.start * HIDDEN..tokens.queries.end * HIDDEN];
        let [mut connector] = project(pool, &mut scratch, [&self.connector_in], queries)?;
        round_bf16(&mut connector);
        #[cfg(feature = "parity-trace")]
        super::trace(
            "text_connector_in",
            &connector,
            &[QUERY_ROWS, CONNECTOR_HIDDEN],
        )?;
        for layer in &self.connector {
            layer.forward(pool, &mut scratch, &mut connector)?;
        }
        normalize(&mut connector, &self.connector_norm, RMS_EPS);
        #[cfg(feature = "parity-trace")]
        super::trace(
            "text_connector_hidden",
            &connector,
            &[QUERY_ROWS, CONNECTOR_HIDDEN],
        )?;
        let [mut connector] = project(pool, &mut scratch, [&self.connector_out], &connector)?;
        round_bf16(&mut connector);
        #[cfg(feature = "parity-trace")]
        super::trace("text_connector", &connector, &[QUERY_ROWS, CONNECTOR_OUT])?;
        Ok(Condition { connector, direct })
    }
}

fn project_direct(
    pool: &ComputePool,
    scratch: &mut PreparedRows,
    norm: &[f32],
    projection: &Linear<'_>,
    input: &mut [f32],
) -> Result<Vec<f32>, String> {
    normalize(input, norm, 1e-5);
    let [mut output] = project(pool, scratch, [projection], input)?;
    round_bf16(&mut output);
    Ok(output)
}

pub(super) struct PromptTokens {
    ids: Vec<u32>,
    positions: Vec<[i32; 3]>,
    reference: Option<Range<usize>>,
    queries: Range<usize>,
    direct_rows: usize,
}

impl PromptTokens {
    pub(super) fn new(
        tokenizer: &Tokenizer,
        prompt: &str,
        grid: Option<[usize; 2]>,
    ) -> Result<Self, GenerateError> {
        let reference_rows = match grid {
            Some([h, w]) => h
                .checked_mul(w)
                .filter(|&rows| rows > 0 && rows <= MAX_ROWS - QUERY_ROWS - 2)
                .ok_or_else(|| GenerateError::InvalidInput("Invalid Ming vision grid".into()))?,
            None => 0,
        };
        let image = if grid.is_some() && !prompt.contains("<image>") {
            "<IMAGE>"
        } else {
            ""
        };
        let mut formatted = format!(
            "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off{ROLE_END}\
             <role>HUMAN</role>{image}{prompt}{ROLE_END}<role>ASSISTANT</role>"
        );
        if reference_rows > 0 {
            if formatted.matches("<IMAGE>").count() > 1 {
                return Err(GenerateError::InvalidInput(
                    "Ming supports one reference image per prompt".into(),
                ));
            }
            let expansion = format!("<image>{}</image>\n", "<imagePatch>".repeat(reference_rows));
            formatted = formatted.replacen("<IMAGE>", &expansion, 1);
        }
        let encoding = tokenizer
            .encode(formatted.as_str(), false)
            .map_err(|err| format!("Ming prompt tokenization failed: {err}"))?;
        let mut ids = encoding.get_ids().to_vec();
        let direct_rows = ids.len();
        if direct_rows > MAX_ROWS - QUERY_ROWS - 2 {
            return Err(GenerateError::InvalidInput(format!(
                "Ming prompt exceeds the {MAX_ROWS}-token MLLM context"
            )));
        }
        let reference = match (ids.iter().position(|&id| id == IMAGE_PATCH), grid) {
            (Some(start), Some(_))
                if ids.get(start.wrapping_sub(1)) == Some(&IMAGE_START)
                    && ids.get(start + reference_rows) == Some(&IMAGE_END)
                    && ids[start..start + reference_rows]
                        .iter()
                        .all(|&id| id == IMAGE_PATCH)
                    && !ids[start + reference_rows..].contains(&IMAGE_PATCH) =>
            {
                Some(start..start + reference_rows)
            }
            (None, None) => None,
            _ => {
                return Err(GenerateError::InvalidInput(
                    "Ming prompt image patches must match its reference grid".into(),
                ));
            }
        };
        if ids.contains(&VIDEO_PATCH) {
            return Err(GenerateError::InvalidInput(
                "Ming image generation requires a still-image prompt".into(),
            ));
        }
        ids.push(IMAGE_START);
        let queries = ids.len()..ids.len() + QUERY_ROWS;
        ids.resize(queries.end, IMAGE_PATCH);
        ids.push(IMAGE_END);

        let positions = prompt_positions(ids.len(), reference.clone().zip(grid), queries.clone());
        Ok(Self {
            ids,
            positions,
            reference,
            queries,
            direct_rows,
        })
    }
}

fn prompt_positions(
    rows: usize,
    reference: Option<(Range<usize>, [usize; 2])>,
    queries: Range<usize>,
) -> Vec<[i32; 3]> {
    let mut positions = vec![[0; 3]; rows];
    let mut row = 0;
    let mut time = 0;
    // The official video_rope places the learned query on a 1×256 strip.
    for (span, [height, width]) in reference.into_iter().chain([(queries, [1, QUERY_ROWS])]) {
        for p in &mut positions[row..span.start] {
            *p = [time; 3];
            time += 1;
        }
        let center_h = ((height - 1) / 2) as i32;
        let center_w = ((width - 1) / 2) as i32;
        for (i, p) in positions[span.clone()].iter_mut().enumerate() {
            *p = [
                time,
                time + (i / width) as i32 - center_h,
                time + (i % width) as i32 - center_w,
            ];
        }
        time += 1;
        row = span.end;
    }
    for p in &mut positions[row..] {
        *p = [time; 3];
        time += 1;
    }
    positions
}

struct ConnectorLayer<'a> {
    input_norm: Vec<f32>,
    query: Linear<'a>,
    key: Linear<'a>,
    value: Linear<'a>,
    attention_out: Linear<'a>,
    post_norm: Vec<f32>,
    mlp: Mlp<'a>,
}

impl<'a> ConnectorLayer<'a> {
    fn load(source: &'a dyn TensorSource, index: usize) -> Result<Self, String> {
        let prefix = format!("model.layers.{index}");
        let linear = |name, out, bias| {
            linear(
                source,
                &format!("{prefix}.self_attn.{name}"),
                CONNECTOR_HIDDEN,
                out,
                bias,
            )
        };
        Ok(Self {
            input_norm: norm_weight(
                source,
                &format!("{prefix}.input_layernorm"),
                CONNECTOR_HIDDEN,
            )?,
            query: linear("q_proj", CONNECTOR_HIDDEN, true)?,
            key: linear("k_proj", CONNECTOR_KV_HEADS * HEAD_DIM, true)?,
            value: linear("v_proj", CONNECTOR_KV_HEADS * HEAD_DIM, true)?,
            attention_out: linear("o_proj", CONNECTOR_HIDDEN, false)?,
            post_norm: norm_weight(
                source,
                &format!("{prefix}.post_attention_layernorm"),
                CONNECTOR_HIDDEN,
            )?,
            mlp: Mlp::load(
                source,
                &format!("{prefix}.mlp"),
                CONNECTOR_HIDDEN,
                CONNECTOR_FFN,
            )?,
        })
    }

    fn forward(
        &self,
        pool: &ComputePool,
        scratch: &mut PreparedRows,
        hidden: &mut [f32],
    ) -> Result<(), String> {
        let mut norm = hidden.to_vec();
        normalize(&mut norm, &self.input_norm, RMS_EPS);
        let [mut query, mut key, mut value] =
            project(pool, scratch, [&self.query, &self.key, &self.value], &norm)?;
        for branch in [&mut query, &mut key, &mut value] {
            round_bf16(branch);
        }
        for (position, (query, key)) in query
            .chunks_exact_mut(CONNECTOR_HEADS * HEAD_DIM)
            .zip(key.chunks_exact_mut(CONNECTOR_KV_HEADS * HEAD_DIM))
            .enumerate()
        {
            for head in query
                .chunks_exact_mut(HEAD_DIM)
                .chain(key.chunks_exact_mut(HEAD_DIM))
            {
                rope_neox_inplace(head, position, HEAD_DIM, 1_000_000.0);
            }
        }
        round_bf16(&mut query);
        round_bf16(&mut key);
        let mut attention = attention_online(
            &query,
            &key,
            &value,
            AttentionSpec {
                query_tokens: QUERY_ROWS,
                key_tokens: QUERY_ROWS,
                query_heads: CONNECTOR_HEADS,
                key_value_heads: CONNECTOR_KV_HEADS,
                head_dim: HEAD_DIM,
                causal: false,
                scale: (HEAD_DIM as f32).sqrt().recip(),
            },
        )?;
        round_bf16(&mut attention);
        let [mut attention] = project(pool, scratch, [&self.attention_out], &attention)?;
        round_bf16(&mut attention);
        vec_add_into(&attention, hidden);
        round_bf16(hidden);
        norm.copy_from_slice(hidden);
        normalize(&mut norm, &self.post_norm, RMS_EPS);
        vec_add_into(&self.mlp.forward(pool, scratch, &norm)?, hidden);
        round_bf16(hidden);
        Ok(())
    }
}

struct Mlp<'a> {
    gate: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
}

impl<'a> Mlp<'a> {
    fn load(
        source: &'a dyn TensorSource,
        name: &str,
        hidden: usize,
        ffn: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            gate: linear(source, &format!("{name}.gate_proj"), hidden, ffn, false)?,
            up: linear(source, &format!("{name}.up_proj"), hidden, ffn, false)?,
            down: linear(source, &format!("{name}.down_proj"), ffn, hidden, false)?,
        })
    }

    fn forward(
        &self,
        pool: &ComputePool,
        scratch: &mut PreparedRows,
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        let [mut gate, mut up] = project(pool, scratch, [&self.gate, &self.up], input)?;
        round_bf16(&mut gate);
        round_bf16(&mut up);
        silu_inplace(&mut gate);
        round_bf16(&mut gate);
        vec_mul_inplace(&gate, &mut up);
        round_bf16(&mut up);
        let [mut output] = project(pool, scratch, [&self.down], &up)?;
        round_bf16(&mut output);
        Ok(output)
    }
}

pub(super) fn project<const N: usize>(
    pool: &ComputePool,
    scratch: &mut PreparedRows,
    layers: [&Linear<'_>; N],
    input: &[f32],
) -> Result<[Vec<f32>; N], String> {
    let width = layers[0].n_in();
    let rows = input.len() / width;
    let bindings = layers.map(|layer| LinearBinding::weight_only(layer.binding().weight));
    scratch.prepare(input, rows, width, false, false)?;
    let mut outputs: [Vec<f32>; N] = layers.map(|layer| vec![0.0; rows * layer.n_out()]);
    if bindings
        .iter()
        .any(|binding| binding.mode == LinearMode::WeightOnly)
    {
        for (binding, output) in bindings.into_iter().zip(&mut outputs) {
            if binding.mode == LinearMode::WeightOnly {
                if binding.weight.n_in != width {
                    return Err("prepared rows do not match weight input width".into());
                }
                // Requantizing activations can change the expert routing.
                binding.weight.matmul_weight_only(input, output, pool);
            } else {
                scratch.matmul(binding.weight, input, output, pool)?;
            }
        }
    } else {
        let mut outputs_mut = outputs.iter_mut();
        scratch.matmul_group(
            input,
            bindings.map(|binding| (binding.weight, outputs_mut.next().unwrap().as_mut_slice())),
            pool,
        )?;
    }
    for (layer, output) in layers.into_iter().zip(&mut outputs) {
        if let Some(bias) = layer.bias() {
            for row in output.chunks_exact_mut(layer.n_out()) {
                vec_add_into(bias, row);
            }
        }
    }
    Ok(outputs)
}

fn norm_weight(source: &dyn TensorSource, name: &str, width: usize) -> Result<Vec<f32>, String> {
    load_float_values(source, &format!("{name}.weight"), &[width as u64])
}

fn bf16(value: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(value))
}

fn round_bf16(values: &mut [f32]) {
    bf16_round_inplace(values);
}

fn normalize(values: &mut [f32], weight: &[f32], eps: f32) {
    for row in values.chunks_exact_mut(weight.len()) {
        rms_unit_inplace(row, eps);
        round_bf16(row);
        vec_mul_inplace(weight, row);
        round_bf16(row);
    }
}

#[cfg(test)]
mod tests;
