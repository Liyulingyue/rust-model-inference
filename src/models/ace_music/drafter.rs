//! The DSpark draft model of the ACE-Music package.
//!
//! The release ships the draft inside the same package as the language
//! model, under the `drafter.` namespace.  The upstream does not load that
//! copy: `acemusic/backend/pytorch/lm_reduce_drafter.py` reduces it first.
//! The reduction keeps the rows the music stage can emit, drops the draft's
//! own embedding (the target's is shared) and writes the `d2t` table that
//! maps a draft row to a token id:
//!
//! ```text
//! limit  = the target's end-of-text id          (248044)
//! rows   = vocabulary - limit                   (32801)
//! head   = lm_head[limit:]                      the rows the draft may propose
//! markov = markov_w2[limit:]                    the same rows, projected
//! d2t[i] = limit + i                            the token id of draft row i
//! ```
//!
//! The engine applies the same reduction at load time and then loads the
//! draft through the shared DSpark machinery
//! ([`crate::models::dflash`]), which expects a DFlash *sidecar*: its own
//! tensor names (`fc.weight`, `blk.{n}.attn_norm.weight`, ...) and the
//! `dflash.*` metadata.  [`DrafterSource`] presents the package's draft as
//! one, so the shared loader needs no change.
//!
//! Two conventions differ between the upstream and this repository:
//!
//! * vLLM reads `d2t` as an *offset* (`token = draft_id + d2t[draft_id]`)
//!   and the upstream writes a constant; the DSpark loader here maps a row
//!   to its token id directly, so the table holds `limit + i`.
//! * the upstream reduces the checkpoint before it is quantised; the engine
//!   reduces the quantised rows.  A quantised row is independent of its
//!   neighbours, so the two are bit-identical.

use std::collections::HashMap;
use std::sync::Arc;

use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
use crate::models::dflash::trunk::weights::load_weight;
use crate::models::dflash::trunk::DflashWeights;

/// The draft's namespace inside the package.
pub const DRAFTER_PREFIX: &str = "drafter.";

/// The metadata namespace the draft's own hyper-parameters live under.
pub const DRAFTER_META: &str = "ace_music.drafter.";

/// The reduction the upstream applies to the draft before it runs.
///
/// The policy is the part of the draft that the upstream's own code
/// decides: which rows survive the reduction, and which visits of the
/// looped target the draft reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterPolicy {
    /// The first token id the reduced draft may propose: the target's
    /// end-of-text id.
    pub text_limit: u32,
    /// The logical visits of the looped target the draft reads.
    ///
    /// The upstream's `loop_config.py` takes them from the checkpoint's
    /// `target_layer_ids_by_depth` and checks every one of them against
    /// `0 <= i < 16 + 8 * depth` — the number of logical visits the loop
    /// runs.  This is the same number, taken from the engine's own plan.
    pub taps: Vec<usize>,
    /// The number of logical visits the target runs.
    pub visits: usize,
}

impl DrafterPolicy {
    /// Read the policy from the package's metadata.
    ///
    /// `visits` is the number of logical visits the target's loop runs; the
    /// upstream checks its taps against the same count.
    pub fn from_source(source: &dyn TensorSource, visits: usize) -> Result<Self, String> {
        let limit = source
            .metadata(&format!("{DRAFTER_META}text_limit"))
            .and_then(MetaValue::to_u64)
            .ok_or_else(|| format!("Missing or invalid {DRAFTER_META}text_limit"))?;
        let limit = u32::try_from(limit)
            .map_err(|_| format!("{DRAFTER_META}text_limit does not fit u32"))?;
        // The upstream's limit is the target's end-of-text id; the package
        // carries both, and they have to agree.
        let eos = source
            .metadata("tokenizer.ggml.eos_token_id")
            .and_then(MetaValue::to_u64)
            .ok_or_else(|| "Missing or invalid tokenizer.ggml.eos_token_id".to_string())?;
        if eos != u64::from(limit) {
            return Err(format!(
                "The ACE-Music draft's text limit {limit} is not the target's eos token {eos}"
            ));
        }
        let taps = source
            .metadata(&format!("{DRAFTER_META}target_layers"))
            .and_then(MetaValue::to_arr)
            .map(|values| {
                values
                    .iter()
                    .filter_map(MetaValue::to_u64)
                    .map(|value| value as usize)
                    .collect::<Vec<_>>()
            })
            .ok_or_else(|| format!("Missing or invalid {DRAFTER_META}target_layers"))?;
        if taps.is_empty() {
            return Err("The ACE-Music draft has no taps".into());
        }
        for tap in &taps {
            if *tap >= visits {
                return Err(format!(
                    "The ACE-Music draft taps {taps:?} but the loop runs {visits} visits"
                ));
            }
        }
        Ok(Self {
            text_limit: limit,
            taps,
            visits,
        })
    }

    /// The number of rows the reduced head keeps.
    pub fn draft_vocab(&self, vocabulary: usize) -> usize {
        vocabulary.saturating_sub(self.text_limit as usize)
    }
}

/// A view of the package that presents its draft as a DFlash sidecar.
///
/// The view translates three things: the metadata (`dflash.*` ← the
/// package's own `ace_music.drafter.*`), the tensor names, and the two
/// tensors the reduction cuts.
pub struct DrafterSource {
    inner: Arc<dyn TensorSource>,
    metadata: HashMap<String, MetaValue>,
    /// The reduced head: the rows from the text limit up.
    head: TensorInfo,
    /// The reduced Markov projection.
    markov_w2: TensorInfo,
    /// The draft row to token id map.
    d2t: Vec<u8>,
    d2t_info: TensorInfo,
    /// The text limit the reduction cut at.
    limit: usize,
    /// The bytes one row of the head and of the Markov projection take.
    head_row: usize,
    markov_row: usize,
}

impl DrafterSource {
    /// The package the view reads.
    pub fn source(&self) -> &Arc<dyn TensorSource> {
        &self.inner
    }
}

impl DrafterSource {
    /// Build the view over the package.
    pub fn new(inner: Arc<dyn TensorSource>, policy: &DrafterPolicy) -> Result<Self, String> {
        let metadata = translate_metadata(inner.as_ref());
        let limit = policy.text_limit as usize;
        let vocabulary = inner
            .tensor_info("drafter.markov_head.markov_w1.weight")
            .and_then(|info| info.dims.get(1).copied())
            .ok_or_else(|| "The ACE-Music package has no draft Markov table".to_string())?
            as usize;
        if limit == 0 || limit >= vocabulary {
            return Err(format!(
                "The ACE-Music draft's text limit {limit} is outside the vocabulary {vocabulary}"
            ));
        }
        let rows = vocabulary - limit;
        let head_info = inner
            .tensor_info("drafter.output.weight")
            .ok_or_else(|| "The ACE-Music package has no draft head".to_string())?;
        let markov_info = inner
            .tensor_info("drafter.markov_head.markov_w2.weight")
            .ok_or_else(|| "The ACE-Music package has no draft Markov projection".to_string())?;
        for (name, info) in [
            ("drafter.output.weight", &head_info),
            ("drafter.markov_head.markov_w2.weight", &markov_info),
        ] {
            let out = info.dims.get(1).copied().unwrap_or(0) as usize;
            if out != vocabulary {
                return Err(format!(
                    "{name} projects onto {out} rows, not the vocabulary {vocabulary}"
                ));
            }
        }
        let head_row = head_info.ggml_type.nbytes(head_info.dims[0] as usize);
        let markov_row = markov_info.ggml_type.nbytes(markov_info.dims[0] as usize);
        let head = cut_rows(&head_info, limit, rows);
        let markov_w2 = cut_rows(&markov_info, limit, rows);
        // The draft row to token id map: the upstream writes a constant
        // offset for vLLM, the loader here wants the id itself.
        let mut d2t = Vec::with_capacity(rows * 8);
        for row in 0..rows {
            d2t.extend_from_slice(&((limit + row) as i64).to_le_bytes());
        }
        let d2t_info = TensorInfo {
            name: "d2t".to_string(),
            dims: vec![rows as u64],
            ggml_type: crate::core::tensor::GGMLType::I64,
            offset: 0,
        };
        Ok(Self {
            inner,
            metadata,
            head,
            markov_w2,
            d2t,
            d2t_info,
            limit,
            head_row,
            markov_row,
        })
    }

    /// The bytes of the last `rows` rows of a two-dimensional tensor.
    fn cut(&self, package: &str, row_bytes: usize) -> Option<&[u8]> {
        let bytes = self.inner.tensor_slice(package)?;
        let start = self.limit.checked_mul(row_bytes)?;
        bytes.get(start..)
    }
}

/// The reduced head's header: the same tensor with the first `limit` rows
/// cut off.
fn cut_rows(info: &TensorInfo, limit: usize, rows: usize) -> TensorInfo {
    let mut dims = info.dims.clone();
    if dims.len() >= 2 {
        dims[1] = rows as u64;
    }
    TensorInfo {
        name: info.name.clone(),
        dims,
        ggml_type: info.ggml_type,
        offset: info.offset,
    }
}

/// The package's name for a DFlash tensor name.
///
/// `None` means the package does not carry that tensor: the optional ones
/// of the Inkling 2 variant and of the plain DFlash files.
fn package_name(name: &str) -> Option<String> {
    let mapped = match name {
        "fc.weight" => "drafter.fc.weight",
        "enc.output_norm.weight" => "drafter.hidden_norm.weight",
        "output_norm.weight" => "drafter.norm.weight",
        "output.weight" => "drafter.output.weight",
        "markov_w1.weight" => "drafter.markov_head.markov_w1.weight",
        "markov_w2.weight" => "drafter.markov_head.markov_w2.weight",
        "conf_proj.weight" => "drafter.confidence_head.proj.weight",
        "conf_proj.bias" => "drafter.confidence_head.proj.bias",
        other => {
            let block = other.strip_prefix("blk.")?;
            // The package names the norm in front of the FFN the way the
            // Qwen3 trunk does; DFlash calls it `ffn_norm`.
            let block = block.replace("ffn_norm.weight", "post_attention_norm.weight");
            return Some(format!("drafter.blk.{block}"));
        }
    };
    Some(mapped.to_string())
}

/// Translate the package's metadata into the DFlash sidecar's.
///
/// The recurrent Markov head is the Inkling 2 variant, whose head reads a
/// `joint_proj` instead of a `markov_w2` chain; the package's draft is the
/// plain one, whose confidence head reads the Markov state.  The two flags
/// therefore mean opposite things, and this one is `false`.
fn translate_metadata(inner: &dyn TensorSource) -> HashMap<String, MetaValue> {
    let mut map: HashMap<String, MetaValue> = HashMap::new();
    let mut copy = |from: &str, to: &str| {
        if let Some(value) = inner.metadata(from) {
            map.insert(to.to_string(), value.clone());
        }
    };
    copy(&format!("{DRAFTER_META}layers"), "dflash.block_count");
    copy(
        &format!("{DRAFTER_META}hidden_size"),
        "dflash.embedding_length",
    );
    copy(
        &format!("{DRAFTER_META}intermediate_size"),
        "dflash.feed_forward_length",
    );
    copy(
        &format!("{DRAFTER_META}attention_heads"),
        "dflash.attention.head_count",
    );
    copy(
        &format!("{DRAFTER_META}attention_heads_kv"),
        "dflash.attention.head_count_kv",
    );
    copy(
        &format!("{DRAFTER_META}head_dim"),
        "dflash.attention.key_length",
    );
    copy(
        &format!("{DRAFTER_META}head_dim"),
        "dflash.attention.value_length",
    );
    copy(
        &format!("{DRAFTER_META}context_length"),
        "dflash.context_length",
    );
    copy(
        &format!("{DRAFTER_META}rms_norm_eps"),
        "dflash.attention.layer_norm_rms_epsilon",
    );
    copy(
        &format!("{DRAFTER_META}rope_theta"),
        "dflash.rope.freq_base",
    );
    copy(
        &format!("{DRAFTER_META}head_dim"),
        "dflash.rope.dimension_count",
    );
    copy(&format!("{DRAFTER_META}block_size"), "dflash.block_size");
    copy(
        &format!("{DRAFTER_META}target_layers"),
        "dflash.target_layers",
    );
    copy(
        &format!("{DRAFTER_META}sample_from_anchor"),
        "dflash.sample_from_anchor",
    );
    copy(
        &format!("{DRAFTER_META}confidence_head"),
        "dflash.has_confidence_head",
    );
    copy(
        "tokenizer.ggml.mask_token_id",
        "tokenizer.ggml.mask_token_id",
    );
    map.insert(
        "dflash.has_markov_context".to_string(),
        MetaValue::Bool(false),
    );
    map
}

impl TensorSource for DrafterSource {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key).or_else(|| self.inner.metadata(key))
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        match name {
            "output.weight" => Some(&self.head),
            "markov_w2.weight" => Some(&self.markov_w2),
            "d2t" => Some(&self.d2t_info),
            other => {
                let package = package_name(other)?;
                self.inner.tensor_info(&package)
            }
        }
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        match name {
            "output.weight" => self.cut("drafter.output.weight", self.head_row),
            "markov_w2.weight" => self.cut("drafter.markov_head.markov_w2.weight", self.markov_row),
            "d2t" => Some(&self.d2t),
            other => {
                let package = package_name(other)?;
                self.inner.tensor_slice(&package)
            }
        }
    }
}

/// Load the draft's weights through the view.
///
/// The draft shares the target's embedding table, so the caller passes the
/// target's own `token_embd.weight` to
/// [`DflashSession::new`](crate::models::dflash::trunk::DflashSession::new).
pub fn load_weights<'a>(view: &'a DrafterSource) -> Result<DflashWeights<'a>, String> {
    crate::models::dflash::trunk::load_weights(view)
}

/// The target's embedding table, which the draft shares.
///
/// The DSpark session takes the embedding by value, and the trunk keeps its
/// own; the table is read again from the package instead, which shares the
/// mapping and costs nothing.
pub fn target_embedding<'a>(
    source: &'a dyn TensorSource,
) -> Option<crate::ops::kernel::Weight<'a>> {
    load_weight(source, "token_embd.weight")
}
