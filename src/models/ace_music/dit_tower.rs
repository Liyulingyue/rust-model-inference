//! The diffusion transformer's main tower.
//!
//! The main tower is the diffusion transformer's backbone: a Qwen3.5 stack
//! of 24 layers (hidden 2048, the same 3:1 gated-delta-net/attention mix as
//! the language model) with three differences from the text towers:
//!
//! * its attention is **bidirectional** -- the upstream builds it with
//!   `is_causal = not bidirectional`, and the window it sees is the whole
//!   packed sequence;
//! * the **odd** gated-delta-net layers scan the sequence **backwards**:
//!   the upstream runs the whole layer on the reversed rows and reverses
//!   the result back;
//! * its last six layers (18..23) read the **refiner**: the mixer's query
//!   at the audio rows attends to sixteen learned rows per head, and the
//!   result is added to the mixer's output, scaled.
//!
//! The tower has no embedding of its own -- the flow model's wrapper feeds
//! it the packed window -- so the trunk's loader is handed the language
//! model's embedding, which has the shape it checks for and which the tower
//! never reads.

use std::sync::Arc;

use crate::core::scratchpad::KvCache;
use crate::core::tensor::{load_f32_tensor_flat, MetaValue, TensorInfo, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::models::qwen35::trunk::forward::RecurrentInput;
use crate::models::qwen35::trunk::{HybridTrunk, Qwen35Config, Qwen35Scratchpad};
use crate::ops::nn::{attention_on_cpu, AttentionSpec};

use super::session::load_upstream_weight;

/// The namespace of the main tower's weights.
const MAIN_PREFIX: &str = "dit.model.";

/// The first layer of the refiner band.
const REFINER_FIRST: usize = 18;

/// The number of layers in the refiner band.
const REFINER_LAYERS: usize = 6;

/// The number of learned rows the refiner attends to.
const REFINER_ROWS: usize = 16;

/// A view of the package that reads the main tower's tensors under the
/// trunk's own names.
struct MainTowerSource {
    source: Arc<dyn TensorSource>,
}

impl MainTowerSource {
    fn map(&self, name: &str) -> String {
        match name {
            // The main tower has no embedding: the flow model's wrapper
            // builds the packed window and hands it over. The trunk's loader
            // checks that an embedding exists and has the tower's shape, so
            // it is handed the language model's -- which has exactly that
            // shape and which this tower never reads.
            "token_embd.weight" | "output.weight" => "token_embd.weight".to_string(),
            // The main tower's final norm.
            "output_norm.weight" => format!("{MAIN_PREFIX}final_norm.weight"),
            name => format!("{MAIN_PREFIX}{name}"),
        }
    }
}

impl TensorSource for MainTowerSource {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.source.metadata(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.source.tensor_info(&self.map(name))
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.source.tensor_slice(&self.map(name))
    }
}

/// The refiner weights of one layer.
struct Refiner {
    /// The learned keys: `REFINER_ROWS` rows of the tower's width.
    key: Vec<f32>,
    /// The learned values, the same shape.
    value: Vec<f32>,
    /// The scale the update is added with.
    scale: f32,
}

/// The diffusion transformer's main tower.
pub struct MainTower<'a> {
    /// The prefixed view the trunk's weights borrow from. It is declared
    /// first so it is dropped last.
    _view: Arc<dyn TensorSource>,
    trunk: HybridTrunk<'a>,
    /// The refiner weights of the last six layers.
    refiners: Vec<Refiner>,
}

impl<'a> MainTower<'a> {
    /// Load the main tower.
    ///
    /// The tower's configuration is the language model's -- the two stacks
    /// have the same width, the same depth, the same head counts and the
    /// same gated-delta-net dimensions -- with one difference: the
    /// attention is not causal.
    pub fn from_source(source: Arc<dyn TensorSource>) -> Result<Self, String> {
        let mut config = Qwen35Config::from_source_for_arch(source.as_ref(), super::ARCH)?;
        config.bidirectional = true;
        let width = config.n_embd;
        let view: Arc<dyn TensorSource> = Arc::new(MainTowerSource {
            source: source.clone(),
        });
        // The view is kept alive by the `Arc` this tower owns, so the
        // pointer into it stays valid for as long as the trunk borrows it.
        let view_ref: &'a dyn TensorSource = unsafe { &*Arc::as_ptr(&view) };
        let trunk = HybridTrunk::load_trunk_with(view_ref, config, false, load_upstream_weight)?;
        let mut refiners = Vec::with_capacity(REFINER_LAYERS);
        for index in REFINER_FIRST..REFINER_FIRST + REFINER_LAYERS {
            let key = load_f32_tensor_flat(
                source.as_ref(),
                &format!("{MAIN_PREFIX}blk.{index}.refiner_key"),
                REFINER_ROWS * width,
            )?;
            let value = load_f32_tensor_flat(
                source.as_ref(),
                &format!("{MAIN_PREFIX}blk.{index}.refiner_value"),
                REFINER_ROWS * width,
            )?;
            let scale = load_f32_tensor_flat(
                source.as_ref(),
                &format!("{MAIN_PREFIX}blk.{index}.refiner_scale"),
                1,
            )?;
            refiners.push(Refiner {
                key,
                value,
                scale: scale[0],
            });
        }
        Ok(Self {
            _view: view,
            trunk,
            refiners,
        })
    }

    /// The tower's configuration.
    pub fn config(&self) -> &Qwen35Config {
        &self.trunk.config
    }

    /// The number of layers the refiner band covers.
    pub fn refiner_band(&self) -> (usize, usize) {
        (REFINER_FIRST, REFINER_FIRST + REFINER_LAYERS)
    }

    /// Run the tower over a packed window.
    ///
    /// `hidden` holds `rows` rows of the tower's width. `audio_start` is the
    /// first audio row: the refiner's update is only added to the rows from
    /// there on, and the rows before it are the prefix (the prompt, the
    /// lyric, the vocal reference and the timestep token).
    pub fn forward(
        &mut self,
        hidden: &[f32],
        rows: usize,
        audio_start: usize,
        pool: &Arc<ComputePool>,
    ) -> Result<Vec<f32>, String> {
        let width = self.trunk.config.n_embd;
        if rows == 0 || hidden.len() != rows * width {
            return Err("the main tower's window does not match its row count".into());
        }
        if audio_start > rows {
            return Err("the main tower's audio start is outside the window".into());
        }
        let layers = self.trunk.config.n_layer;
        let mut kv_cache = KvCache::new_f32(layers, rows, self.trunk.config.n_embd_gqa());
        let mut scratch = Qwen35Scratchpad::new(&self.trunk.config, rows);
        let mut hidden = hidden.to_vec();
        let positions: Vec<[usize; 4]> = (0..rows).map(|index| [index, index, index, 0]).collect();
        // The per-layer dump localizes a divergence: it says which layer the
        // engine and the reference first disagree at. The reference writes
        // three blocks per layer (the state before it, the normed branch and
        // the state after it), so the engine writes the same three.
        let mut layer_dump = std::env::var_os("RMI_ACE_DIT_LAYER_DUMP")
            .map(|path| std::fs::File::create(path).unwrap());

        for index in 0..layers {
            let layer = &self.trunk.layers[index];
            let attention = !self.trunk.config.is_recurrent[index];
            // The upstream's odd gated delta net layers run on the reversed
            // rows: the scan goes backwards and the convolution looks
            // backwards with it.
            let backwards = !attention && index % 2 == 1;

            if let Some(file) = layer_dump.as_mut() {
                dump_rows(file, &hidden, rows, width);
            }
            let mut branch = hidden.clone();
            for row in branch.chunks_exact_mut(width) {
                crate::ops::rms_norm_inplace(row, &layer.attn_norm, self.trunk.config.norm_eps);
            }
            if let Some(file) = layer_dump.as_mut() {
                dump_rows(file, &branch, rows, width);
            }
            let scan = if backwards {
                reverse_rows(&branch, rows, width)
            } else {
                branch
            };

            let mixed = if attention {
                self.trunk.forward_dense_attn_layer_with(
                    layer,
                    index,
                    index,
                    layers,
                    &scan,
                    rows,
                    &mut kv_cache,
                    &mut scratch,
                    pool,
                    &positions,
                    Some(0),
                    self.trunk.interleaved_mrope,
                    None,
                    None,
                    false,
                    #[cfg(feature = "parity-trace")]
                    false,
                )
            } else {
                self.trunk.forward_recurrent_layer(
                    index,
                    index,
                    RecurrentInput::Project(&scan),
                    rows,
                    &mut scratch,
                    pool,
                    false,
                    // The package keeps the native HF layout: every value
                    // head repeats its key head.
                    false,
                    // The upstream's runtime adds the epsilon to the sum of
                    // squares; the trunk's default floors the norm with it.
                    Some(super::upstream_l2_norm),
                    #[cfg(feature = "parity-trace")]
                    false,
                )?
            };
            let mut mixed = if backwards {
                reverse_rows(&mixed, rows, width)
            } else {
                mixed
            };

            if index >= REFINER_FIRST {
                // The refiner reads the mixer's query and adds the update to
                // the audio rows only.
                let query = if attention {
                    attention_query(&scratch.q_buf, rows, &self.trunk.config)
                } else {
                    recurrent_query(&scratch.qkv_buf, rows, &self.trunk.config)
                };
                let query = if backwards {
                    reverse_rows(&query, rows, query.len() / rows)
                } else {
                    query
                };
                let update = self.refiner_update(index, &query, rows, audio_start)?;
                for row in audio_start..rows {
                    let target = &mut mixed[row * width..(row + 1) * width];
                    let source =
                        &update[(row - audio_start) * width..(row - audio_start + 1) * width];
                    let scale = self.refiners[index - REFINER_FIRST].scale;
                    for (target, source) in target.iter_mut().zip(source.iter()) {
                        *target += scale * source;
                    }
                }
            }

            crate::ops::vec_add_into(&mixed, &mut hidden);

            let mut branch = hidden.clone();
            for row in branch.chunks_exact_mut(width) {
                crate::ops::rms_norm_inplace(
                    row,
                    &layer.attn_post_norm,
                    self.trunk.config.norm_eps,
                );
            }
            self.trunk
                .forward_ffn_parallel(layer, &branch, rows, &mut scratch, pool, true);
            let ffn = scratch.buf[..rows * width].to_vec();
            crate::ops::vec_add_into(&ffn, &mut hidden);
            // The layer is done: the state after it is the third block the
            // reference writes for this layer.
            if let Some(file) = layer_dump.as_mut() {
                dump_rows(file, &hidden, rows, width);
            }
        }

        for row in hidden.chunks_exact_mut(width) {
            crate::ops::rms_norm_inplace(row, &self.trunk.output_norm, self.trunk.config.norm_eps);
        }
        Ok(hidden)
    }

    /// The refiner's update for the audio rows.
    ///
    /// The query at every audio row attends to the sixteen learned rows of
    /// its head, and the result is the update the layer adds to the mixer's
    /// output.
    fn refiner_update(
        &self,
        layer: usize,
        query: &[f32],
        rows: usize,
        audio_start: usize,
    ) -> Result<Vec<f32>, String> {
        let weights = &self.refiners[layer - REFINER_FIRST];
        let width = self.trunk.config.n_embd;
        let (heads, head_dim) = self.refiner_heads(layer);
        let audio_rows = rows - audio_start;
        if audio_rows == 0 {
            return Ok(Vec::new());
        }
        // The query at the audio rows, in the attention's layout:
        // `[rows, heads, head_dim]`.
        let mut query_rows = Vec::with_capacity(audio_rows * width);
        for row in audio_start..rows {
            query_rows.extend_from_slice(&query[row * width..(row + 1) * width]);
        }
        // The learned rows, in the same layout: `[REFINER_ROWS, heads, head_dim]`.
        let mut keys = Vec::with_capacity(REFINER_ROWS * width);
        let mut values = Vec::with_capacity(REFINER_ROWS * width);
        for row in 0..REFINER_ROWS {
            for head in 0..heads {
                let start = row * width + head * head_dim;
                keys.extend_from_slice(&weights.key[start..start + head_dim]);
                values.extend_from_slice(&weights.value[start..start + head_dim]);
            }
        }
        let spec = AttentionSpec {
            query_tokens: audio_rows,
            key_tokens: REFINER_ROWS,
            query_heads: heads,
            key_value_heads: heads,
            head_dim,
            causal: false,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        attention_on_cpu(&query_rows, &keys, &values, spec)
    }

    /// The refiner's head count and head width for one layer.
    ///
    /// The learned rows are shaped for the mixer the layer runs: an
    /// attention layer has eight heads of 256 and a gated delta net layer
    /// sixteen heads of 128. Both spell the tower's width, so the same
    /// learned rows fit either shape.
    fn refiner_heads(&self, layer: usize) -> (usize, usize) {
        let config = &self.trunk.config;
        if config.is_recurrent[layer] {
            (config.ssm_n_group, config.ssm_d_state)
        } else {
            (config.n_head, config.n_embd_head())
        }
    }
}

/// Append the rows of a matrix to the layer dump, as float32.
fn dump_rows(file: &mut std::fs::File, values: &[f32], rows: usize, width: usize) {
    use std::io::Write;
    for row in 0..rows {
        for value in &values[row * width..(row + 1) * width] {
            let _ = file.write_all(&value.to_le_bytes());
        }
    }
}

/// Reverse the rows of a matrix.
fn reverse_rows(values: &[f32], rows: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; values.len()];
    for row in 0..rows {
        let source = &values[(rows - 1 - row) * width..(rows - row) * width];
        out[row * width..(row + 1) * width].copy_from_slice(source);
    }
    out
}

/// The attention layer's query, as the refiner reads it.
///
/// The trunk keeps the normed and rotated queries in its scratch buffer,
/// which is where the upstream's `_attention_with_query` recovers them from.
fn attention_query(buffer: &[f32], rows: usize, config: &Qwen35Config) -> Vec<f32> {
    let heads = config.n_head;
    let head_dim = config.n_embd_head();
    let q_dim = heads * head_dim * 2;
    let mut out = vec![0.0f32; rows * heads * head_dim];
    for row in 0..rows {
        for head in 0..heads {
            let source = row * q_dim + head * head_dim * 2;
            let target = (row * heads + head) * head_dim;
            out[target..target + head_dim].copy_from_slice(&buffer[source..source + head_dim]);
        }
    }
    out
}

/// The gated delta net layer's query, as the refiner reads it.
///
/// The upstream's `_gdn_with_query` recovers the query the convolution
/// produced, before the layer's own normalization: the trunk's scratch
/// buffer keeps exactly that.
fn recurrent_query(buffer: &[f32], rows: usize, config: &Qwen35Config) -> Vec<f32> {
    let key_dim = config.key_dim();
    let mut out = vec![0.0f32; rows * key_dim];
    for row in 0..rows {
        out[row * key_dim..(row + 1) * key_dim]
            .copy_from_slice(&buffer[row * config.conv_dim()..row * config.conv_dim() + key_dim]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_reverse() {
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let reversed = reverse_rows(&values, 3, 2);
        assert_eq!(reversed, [5.0, 6.0, 3.0, 4.0, 1.0, 2.0]);
    }
}
