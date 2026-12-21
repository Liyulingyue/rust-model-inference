//! The diffusion transformer's text towers.
//!
//! The release ships two **causal** text towers next to the bidirectional
//! main tower: `prompt_encoder` encodes the caption and `lyrics_encoder`
//! the lyric. Both are ordinary Qwen3.5 text stacks -- the same 3:1 mix of
//! gated-delta-net and full attention layers the language model uses -- with
//! a narrower hidden size (1024 against the language model's 2048) and their
//! own vocabulary (248320 against 280845).
//!
//! They therefore run on the **shared** Qwen3.5 trunk, with three
//! differences from the language model:
//!
//! * their weights live under their own namespace in the package
//!   (`dit.prompt_encoder.blk.0.…`), so the trunk reads them through a
//!   prefix view of the source;
//! * their vocabulary is the *base* one: the music tokens belong to the
//!   language model;
//! * the trunk's arithmetic follows llama.cpp for a BF16 matrix, while this
//!   architecture's declared reference is the upstream implementation, so
//!   the towers load their matrices through the float32-activation kernel
//!   (the same choice the looped language model makes).

use std::sync::Arc;

use crate::core::scratchpad::KvCache;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::models::qwen35::trunk::forward::RecurrentInput;
use crate::models::qwen35::trunk::weights::load_weight;
use crate::models::qwen35::trunk::{HybridTrunk, Qwen35Config, Qwen35Scratchpad};

use super::session::load_upstream_weight;

/// The namespace of the DiT's components inside the package.
pub const DIT_PREFIX: &str = "dit.";

/// Which of the two text towers a tower is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextTowerKind {
    /// The caption's tower.
    Prompt,
    /// The lyric's tower.
    Lyric,
}

impl TextTowerKind {
    /// The namespace the tower's weights live under.
    pub fn namespace(self) -> &'static str {
        match self {
            TextTowerKind::Prompt => "dit.prompt_encoder.",
            TextTowerKind::Lyric => "dit.lyrics_encoder.",
        }
    }
}

/// A view of the package that reads one text tower's tensors under the
/// trunk's own names.
///
/// The trunk asks for `blk.0.attn_q.weight` and `token_embd.weight`; the
/// package holds them as `dit.prompt_encoder.blk.0.attn_q.weight` and
/// `dit.prompt_encoder.token_embd.weight`.
struct TowerSource {
    source: Arc<dyn TensorSource>,
    namespace: &'static str,
}

impl TowerSource {
    fn mapped(&self, name: &str) -> String {
        format!("{}{name}", self.namespace)
    }
}

impl TensorSource for TowerSource {
    fn metadata(&self, key: &str) -> Option<&crate::core::tensor::MetaValue> {
        self.source.metadata(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&crate::core::tensor::TensorInfo> {
        self.source.tensor_info(&self.mapped(name))
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.source.tensor_slice(&self.mapped(name))
    }
}

/// One of the DiT's two text towers.
///
/// The tower's weights borrow the package's bytes through the prefixed view
/// below, and the view is kept alive by the `Arc` the tower owns. The view
/// hands out slices that point into the package, so it has to outlive the
/// trunk -- hence the `Arc` and the pointer to its contents.
pub struct TextTower<'a> {
    kind: TextTowerKind,
    /// The prefixed view the trunk's weights borrow from. It is declared
    /// first so it is dropped last.
    _view: Arc<dyn TensorSource>,
    trunk: HybridTrunk<'a>,
    /// The tower's own vocabulary size.
    vocab_size: usize,
}

impl<'a> TextTower<'a> {
    /// Load one of the two text towers.
    ///
    /// The tower's configuration is the language model's, with three fields
    /// of its own: the hidden size, the feed-forward width and the
    /// vocabulary. The rest -- the head counts, the gated-delta-net's
    /// dimensions, the rotary embedding and the layer pattern -- is the
    /// language model's, and the trunk's loader checks every weight's shape
    /// against it, so a tower that disagreed would fail to load rather than
    /// run with the wrong numbers.
    pub fn from_source(source: Arc<dyn TensorSource>, kind: TextTowerKind) -> Result<Self, String> {
        let mut config = Qwen35Config::from_source_for_arch(source.as_ref(), super::ARCH)?;
        config.n_embd = text_hidden(source.as_ref())?;
        config.n_ff = text_ff(source.as_ref(), kind)?;
        config.vocab_size = text_vocab(source.as_ref())?;
        config.n_layer = text_layers(source.as_ref())?;
        config.is_recurrent = text_layer_types(source.as_ref(), kind, config.n_layer)?;
        config.n_nextn = 0;
        let vocab_size = config.vocab_size;
        let view: Arc<dyn TensorSource> = Arc::new(TowerSource {
            source: Arc::clone(&source),
            namespace: kind.namespace(),
        });
        // The view is kept alive by the `Arc` this tower owns, so the
        // pointer into it stays valid for as long as the trunk borrows it.
        let view_ref: &'a dyn TensorSource = unsafe { &*Arc::as_ptr(&view) };
        let trunk = HybridTrunk::load_trunk_with(view_ref, config, false, load_upstream_weight)?;
        Ok(Self {
            kind,
            _view: view,
            trunk,
            vocab_size,
        })
    }

    /// Which tower this is.
    pub fn kind(&self) -> TextTowerKind {
        self.kind
    }

    /// The tower's vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The tower's configuration.
    pub fn config(&self) -> &Qwen35Config {
        &self.trunk.config
    }

    /// Encode a token sequence and return its hidden states.
    ///
    /// The rows are the tower's final normalized hidden states, one row per
    /// token, which is what the upstream's `Tower.forward` returns and what
    /// the main tower consumes.
    ///
    /// The stack runs here rather than through the trunk's session, for the
    /// same reason the looped language model runs its own loop: the package
    /// keeps the **native** value-head layout, so every recurrent layer has
    /// to read it with `repeat_interleave` off, which is the trunk's
    /// session's default the other way round.
    pub fn encode(
        &mut self,
        token_ids: &[u32],
        pool: &Arc<ComputePool>,
    ) -> Result<Vec<f32>, String> {
        if token_ids.is_empty() {
            return Err("the DiT text towers need at least one token".into());
        }
        let rows = token_ids.len();
        let width = self.trunk.config.n_embd;
        let layers = self.trunk.config.n_layer;
        let mut kv_cache = KvCache::new_f32(layers, rows, self.trunk.config.n_embd_gqa());
        let mut scratch = Qwen35Scratchpad::new(&self.trunk.config, rows);
        let mut hidden = self.trunk.embed_tokens(token_ids)?;
        let positions: Vec<[usize; 4]> = (0..rows).map(|index| [index, index, index, 0]).collect();
        // The per-layer dump localizes a divergence: it says which layer the
        // engine and the reference first disagree at.
        let mut layer_dump = std::env::var_os("RMI_ACE_DIT_LAYER_DUMP").map(|path| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap()
        });

        for index in 0..layers {
            let layer = &self.trunk.layers[index];
            if let Some(file) = layer_dump.as_mut() {
                use std::io::Write;
                for value in &hidden {
                    let _ = file.write_all(&value.to_le_bytes());
                }
            }
            for is_ffn in [false, true] {
                let norm = if is_ffn {
                    &layer.attn_post_norm
                } else {
                    &layer.attn_norm
                };
                let mut branch = hidden.clone();
                for row in branch.chunks_exact_mut(width) {
                    crate::ops::rms_norm_inplace(row, norm, self.trunk.config.norm_eps);
                }
                if let Some(file) = layer_dump.as_mut() {
                    use std::io::Write;
                    for value in &branch {
                        let _ = file.write_all(&value.to_le_bytes());
                    }
                }
                let output = if is_ffn {
                    self.trunk
                        .forward_ffn_parallel(layer, &branch, rows, &mut scratch, pool, true);
                    scratch.buf[..rows * width].to_vec()
                } else if self.trunk.config.is_recurrent[index] {
                    self.trunk.forward_recurrent_layer(
                        index,
                        index,
                        RecurrentInput::Project(&branch),
                        rows,
                        &mut scratch,
                        pool,
                        false,
                        // The package keeps the native HF layout: every
                        // value head repeats its key head.
                        false,
                        // The upstream's runtime adds the epsilon to the sum
                        // of squares; the trunk's default floors the norm
                        // with it (llama.cpp's formula).
                        Some(super::upstream_l2_norm),
                        #[cfg(feature = "parity-trace")]
                        false,
                    )?
                } else {
                    self.trunk.forward_dense_attn_layer_with(
                        layer,
                        index,
                        index,
                        layers,
                        &branch,
                        rows,
                        &mut kv_cache,
                        &mut scratch,
                        pool,
                        &positions,
                        Some(0),
                        true,
                        None,
                        None,
                        false,
                        #[cfg(feature = "parity-trace")]
                        false,
                    )
                };
                crate::ops::vec_add_into(&output, &mut hidden);
            }
            if let Some(file) = layer_dump.as_mut() {
                use std::io::Write;
                for value in &hidden {
                    let _ = file.write_all(&value.to_le_bytes());
                }
            }
        }

        for row in hidden.chunks_exact_mut(width) {
            crate::ops::rms_norm_inplace(row, &self.trunk.output_norm, self.trunk.config.norm_eps);
        }
        Ok(hidden)
    }
}

/// The text tower's hidden size.
fn text_hidden(source: &dyn TensorSource) -> Result<usize, String> {
    metadata_usize(source, "ace_music.dit.text_hidden")
}

/// The text tower's vocabulary size.
fn text_vocab(source: &dyn TensorSource) -> Result<usize, String> {
    metadata_usize(source, "ace_music.dit.text_vocab_size")
}

/// The text tower's depth.
fn text_layers(source: &dyn TensorSource) -> Result<usize, String> {
    metadata_usize(source, "ace_music.dit.text_layers")
}

/// The text tower's feed-forward width, read from its own weights.
fn text_ff(source: &dyn TensorSource, kind: TextTowerKind) -> Result<usize, String> {
    let name = format!("{}blk.0.ffn_gate.weight", kind.namespace());
    let info = source
        .tensor_info(&name)
        .ok_or_else(|| format!("Missing {name}"))?;
    let dims: Vec<usize> = info.dims.iter().map(|value| *value as usize).collect();
    // GGUF stores the dimensions the other way round: the matrix is
    // `n_ff` by `hidden` in torch and `[hidden, n_ff]` in the file.
    match dims.as_slice() {
        [hidden, width] if *hidden == text_hidden(source)? => Ok(*width),
        _ => Err(format!("Unexpected {name} shape: {dims:?}")),
    }
}

/// Which of the text tower's layers are gated-delta-net layers.
///
/// The release's layer pattern is the language model's, but the tower's own
/// weights say which is which: a gated-delta-net layer carries the fused
/// `attn_qkv` matrix and a full attention layer carries `attn_q`.
fn text_layer_types(
    source: &dyn TensorSource,
    kind: TextTowerKind,
    layers: usize,
) -> Result<Vec<bool>, String> {
    let mut types = Vec::with_capacity(layers);
    for index in 0..layers {
        let recurrent = format!("{}blk.{index}.attn_qkv.weight", kind.namespace());
        let attention = format!("{}blk.{index}.attn_q.weight", kind.namespace());
        match (
            source.tensor_info(&recurrent).is_some(),
            source.tensor_info(&attention).is_some(),
        ) {
            (true, false) => types.push(true),
            (false, true) => types.push(false),
            _ => {
                return Err(format!(
                    "the text tower's layer {index} is neither a gated-delta-net nor an attention layer"
                ))
            }
        }
    }
    Ok(types)
}

/// Read one unsigned metadata value.
fn metadata_usize(source: &dyn TensorSource, key: &str) -> Result<usize, String> {
    source
        .metadata(key)
        .and_then(|value| value.to_u64())
        .map(|value| value as usize)
        .ok_or_else(|| format!("Missing {key} metadata"))
}

/// The weight loader the towers use: float32 activations, like the looped
/// language model.
///
/// The shared trunk's loader narrows a BF16 matrix's activations to BF16
/// before the projection, which is llama.cpp's contract. This architecture's
/// reference is the upstream implementation, whose activations are float32,
/// so the towers read the same bytes through the float32 kernel.
pub(crate) fn load_tower_weight<'a>(
    source: &'a dyn TensorSource,
    name: &str,
) -> Option<crate::ops::kernel::Weight<'a>> {
    load_upstream_weight(source, name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The namespace of each tower.
    #[test]
    fn the_towers_have_their_own_namespaces() {
        assert_eq!(TextTowerKind::Prompt.namespace(), "dit.prompt_encoder.");
        assert_eq!(TextTowerKind::Lyric.namespace(), "dit.lyrics_encoder.");
    }
}
