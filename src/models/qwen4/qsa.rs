//! Qwen4's pooled-key sparse attention indexer for a contiguous CPU sequence.
//!
//! See llama.cpp qwen4exp.cpp build_qsa_sel at the Qwen4 oracle pin. The
//! indexer selects original KV rows, not pooled values for the main attention.

use super::config::Qwen4Params;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::models::qwen35::trunk::config::Qwen35Config;
use crate::models::qwen35::trunk::weights::{load_weight, load_weight_f32};
use crate::ops::kernel::{PreparedRows, Weight};
use crate::ops::{dot_f32, rms_norm_inplace, rope_mrope_interleaved, rope_neox_inplace};

pub(crate) struct QsaWeights<'a> {
    query: Weight<'a>,
    key: Weight<'a>,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    heads: usize,
    dim: usize,
    group: usize,
    keep: usize,
}

impl QsaWeights<'static> {
    #[cfg(test)]
    pub(crate) fn two_row_test_fixture() -> Self {
        use crate::ops::kernel::QuantizedTensor;
        let weight = |data| {
            Weight::from_quantized(QuantizedTensor::F32 {
                data,
                n_in: 4,
                n_out: 4,
            })
        };
        let key = (0..16)
            .map(|i| if i % 5 == 0 { 0.5 } else { 0.04 })
            .collect();
        let query = (0..16)
            .map(|i| if i % 5 == 0 { 0.3 } else { -0.02 })
            .collect();
        Self {
            key: weight(key),
            query: weight(query),
            query_norm: vec![1.0; 4],
            key_norm: vec![1.0; 4],
            heads: 1,
            dim: 4,
            group: 2,
            keep: 1,
        }
    }
}

impl<'a> QsaWeights<'a> {
    pub(crate) fn load<S: TensorSource + ?Sized>(
        source: &'a S,
        layer: usize,
        config: &Qwen35Config,
        params: &Qwen4Params,
    ) -> Result<Self, String> {
        let dim = params.indexer_head_dim;
        let heads = params.indexer_n_head;
        let group = params.compress_ratios[layer] as usize;
        let query_width = heads
            .checked_mul(dim)
            .ok_or("Qwen4 QSA query width overflow")?;
        let projection = |kind, width| {
            let name = format!("blk.{layer}.indexer.{kind}_proj.weight");
            let tensor = load_weight(source, &name)
                .ok_or_else(|| format!("Missing or unsupported {name}"))?;
            if (tensor.n_in, tensor.n_out) != (config.n_embd, width) {
                return Err(format!(
                    "{name}: expected shape [{}, {width}]",
                    config.n_embd
                ));
            }
            Ok(tensor)
        };
        let norm = |kind| {
            let name = format!("blk.{layer}.indexer.{kind}_norm.weight");
            let norm = load_weight_f32(source, &name)
                .ok_or_else(|| format!("Missing or unsupported {name}"))?;
            if norm.len() != dim || norm.iter().any(|v| !v.is_finite()) {
                return Err(format!("{name}: expected {dim} finite weights"));
            }
            Ok(norm)
        };
        Ok(Self {
            query: projection("q", query_width)?,
            key: projection("k", dim)?,
            query_norm: norm("q")?,
            key_norm: norm("k")?,
            heads,
            dim,
            group,
            keep: params.indexer_top_k / group,
        })
    }

    /// Write the same raw and pooled keys as selection, but do not project
    /// index queries or score any pools (committed draft replay has no output).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_keys(
        &self,
        cache: &mut QsaCache,
        prepared: &mut PreparedRows,
        input: &[f32],
        base: usize,
        positions: &[[usize; 4]],
        cfg: &Qwen35Config,
        pool: &ComputePool,
    ) -> Result<(), String> {
        self.cache_and_select(cache, prepared, input, base, positions, cfg, pool, false)
            .map(|_| ())
    }

    /// Produce one row list per query; an empty row means the entire causal
    /// prefix fits and the shared attention should use its unchanged dense path.
    pub(crate) fn select(
        &self,
        cache: &mut QsaCache,
        prepared: &mut PreparedRows,
        input: &[f32],
        base: usize,
        positions: &[[usize; 4]],
        cfg: &Qwen35Config,
        pool: &ComputePool,
    ) -> Result<Vec<Vec<usize>>, String> {
        self.cache_and_select(cache, prepared, input, base, positions, cfg, pool, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn cache_and_select(
        &self,
        cache: &mut QsaCache,
        prepared: &mut PreparedRows,
        input: &[f32],
        base: usize,
        positions: &[[usize; 4]],
        cfg: &Qwen35Config,
        pool: &ComputePool,
        need_selection: bool,
    ) -> Result<Vec<Vec<usize>>, String> {
        let rows = positions.len();
        let end = base.checked_add(rows).ok_or("QSA row index overflow")?;
        let n_embd = cfg.n_embd;
        let dim = self.dim;
        let query_width = self.heads * dim;
        let first_sparse = self
            .keep
            .saturating_mul(self.group)
            .saturating_add(self.group - 1);
        let dense_rows = first_sparse.saturating_sub(base).min(rows);
        let sparse_rows = rows - dense_rows;

        // Dense prefixes still append K: a later chunk may be the first to
        // select, and must score pools built during the earlier dense chunks.
        if base > cache.raw.len() / dim {
            return Err(format!("QSA history does not cover prefix of {base} rows"));
        }
        let first_t = positions.first().ok_or("QSA needs at least one query")?[0];
        if (base != 0 && cache.temporal[base - 1] > first_t)
            || positions.windows(2).any(|pair| pair[0][0] > pair[1][0])
        {
            return Err("Qwen4 QSA requires nondecreasing temporal positions".into());
        }
        cache.temporal.truncate(base);
        cache.temporal.extend(positions.iter().map(|pos| pos[0]));
        cache.raw.resize(end * dim, 0.0);
        prepared.prepare(
            input,
            rows,
            n_embd,
            self.key.needs_q8_0_activation(),
            self.key.uses_q8_k(),
        )?;
        prepared.matmul(
            &self.key,
            input,
            &mut cache.raw[base * dim..end * dim],
            pool,
        )?;
        if cache.raw[base * dim..end * dim]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("QSA projected non-finite keys".into());
        }
        let normalize_rotate = |row: &mut [f32], gamma: &[f32], position| {
            rms_norm_inplace(row, gamma, cfg.norm_eps);
            let rot = cfg.rope_dimension_count;
            if rot != 0 {
                if cfg.rope_dimension_sections[0] > 0 && cfg.rope_dimension_sections[1] > 0 {
                    rope_mrope_interleaved(
                        &mut row[..rot],
                        position,
                        cfg.rope_dimension_sections,
                        rot,
                        cfg.rope_freq_base,
                        rot,
                    );
                } else {
                    rope_neox_inplace(&mut row[..rot], position[0], rot, cfg.rope_freq_base);
                }
            }
        };

        // Indexed writes (like the main KV cache) make a failed chunk safe to
        // retry at the same base. Uncommitted entries are not visible to an
        // earlier query, and a retried block recomputes its entire mean.
        cache.starts.resize(end.div_ceil(self.group), [0; 4]);
        for (t, &position) in positions.iter().enumerate() {
            let row = base + t;
            if row % self.group == 0 {
                let [t, y, x, _] = position;
                cache.starts[row / self.group] = [t, y, x, t];
            }
        }
        cache.pooled.resize(end / self.group * dim, 0.0);
        for block in base / self.group..end / self.group {
            let start = block * self.group * dim;
            let pooled = &mut cache.pooled[block * dim..(block + 1) * dim];
            pooled.fill(0.0);
            for member in cache.raw[start..start + self.group * dim].chunks_exact(dim) {
                for (dst, src) in pooled.iter_mut().zip(member) {
                    *dst += src;
                }
            }
            for value in pooled.iter_mut() {
                *value *= 1.0 / self.group as f32;
            }
            normalize_rotate(pooled, &self.key_norm, cache.starts[block]);
        }

        if !need_selection {
            return Ok(Vec::new());
        }
        let mut selections = vec![Vec::new(); dense_rows];
        if sparse_rows == 0 {
            return Ok(selections);
        }
        let input = &input[dense_rows * n_embd..];
        let mut query = vec![0.0; sparse_rows * query_width];
        prepared.prepare(
            input,
            sparse_rows,
            n_embd,
            self.query.needs_q8_0_activation(),
            self.query.uses_q8_k(),
        )?;
        prepared.matmul(&self.query, input, &mut query, pool)?;
        let mut scores = Vec::new();
        for (t, query) in query.chunks_exact_mut(query_width).enumerate() {
            let row = t + dense_rows;
            for head in query.chunks_exact_mut(dim) {
                normalize_rotate(head, &self.query_norm, positions[row]);
            }
            let prefix = base + row + 1;
            let complete = prefix / self.group;
            selections.push(pick_rows(
                query,
                &cache.pooled[..complete * dim],
                dim,
                self.keep,
                self.group,
                prefix,
                &mut scores,
            )?);
        }
        Ok(selections)
    }
}

/// Only full, visible pools participate in top-k. Keep the unfinished tail
/// unconditionally (even if that exceeds the nominal selected-token budget).
fn pick_rows(
    query: &[f32],
    pooled: &[f32],
    dim: usize,
    keep: usize,
    group: usize,
    prefix: usize,
    scores: &mut Vec<(usize, f32)>,
) -> Result<Vec<usize>, String> {
    let complete = prefix / group;
    if complete <= keep {
        return Ok(Vec::new());
    }
    scores.clear();
    let scale = 1.0 / (dim as f32).sqrt();
    for (block, key) in pooled.chunks_exact(dim).enumerate() {
        let mut score = 0.0;
        for head in query.chunks_exact(dim) {
            let dot = dot_f32(head, key, dim);
            if !dot.is_finite() {
                return Err("QSA indexer produced a non-finite score".into());
            }
            score += dot.max(0.0) * scale;
        }
        if !score.is_finite() {
            return Err("QSA indexer produced a non-finite score".into());
        }
        scores.push((block, score));
    }
    // The oracle does not specify an ID order at tied scores. Choose the
    // earlier block to make CPU chunking and single-row decode deterministic.
    let (selected, _, _) =
        scores.select_nth_unstable_by(keep, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    selected.sort_unstable_by_key(|&(block, _)| block);
    let mut rows = Vec::with_capacity(keep * group + prefix % group);
    for &(block, _) in selected.iter() {
        rows.extend(block * group..(block + 1) * group);
    }
    rows.extend(complete * group..prefix);
    Ok(rows)
}

/// F32 indexer keys, matching the trunk's F32 K cache policy. The pooled keys
/// are indexed by block ordinal; each block starts at its first KV row.
#[derive(Default)]
pub(crate) struct QsaCache {
    raw: Vec<f32>,
    temporal: Vec<usize>,
    starts: Vec<[usize; 4]>,
    pooled: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_uses_relu_per_head_then_expands_winning_blocks_and_tail() {
        let q = [2.0, 0.0, -1.0, 2.0];
        // Rectified sums: 2, 4, and 1. The middle block wins; its
        // negative dot from head 0 must not subtract from head 1.
        let k = [1.0, 0.0, -2.0, 1.0, -1.0, 0.0];
        let mut scores = Vec::new();
        let rows = pick_rows(&q, &k, 2, 1, 4, 14, &mut scores).unwrap();
        assert_eq!(rows, [4, 5, 6, 7, 12, 13]);
    }

    #[test]
    fn projected_indexer_is_chunk_and_retry_invariant_across_the_sparse_boundary() {
        use crate::models::qwen35::trunk::tests::tiny_dense_session_model;
        use crate::ops::kernel::QuantizedTensor;

        let model = tiny_dense_session_model();
        let mut config = model.config;
        config.rope_dimension_count = 0;
        let weight = |data| {
            Weight::from_quantized(QuantizedTensor::F32 {
                data,
                n_in: 4,
                n_out: 2,
            })
        };
        let indexer = QsaWeights {
            query: weight(vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            key: weight(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            query_norm: vec![1.0; 2],
            key_norm: vec![1.0; 2],
            heads: 1,
            dim: 2,
            group: 2,
            keep: 1,
        };
        #[rustfmt::skip]
        let rows = [
             1.0,  0.0, 1.0, 0.0,
             1.0,  0.0, 1.0, 0.0,
             0.0, -2.0, 1.0, 0.0,
             0.0, -2.0, 1.0, 0.0,
             0.0,  1.0, 1.0, 0.0,
             0.0,  1.0, 0.0, 1.0,
        ];
        let positions = [
            [10, 10, 10, 0],
            [10, 11, 10, 0],
            [50, 50, 50, 0],
            [50, 50, 51, 0],
            [50, 51, 50, 0],
            [70, 70, 70, 0],
        ];
        let pool = ComputePool::new(1);
        let mut prepared = PreparedRows::new(6, 4);
        let mut full_cache = QsaCache::default();
        let expected = vec![
            vec![],
            vec![],
            vec![],
            vec![0, 1],
            vec![0, 1, 4],
            vec![4, 5],
        ];
        let full = indexer
            .select(
                &mut full_cache,
                &mut prepared,
                &rows,
                0,
                &positions,
                &config,
                &pool,
            )
            .unwrap();
        assert_eq!(full, expected);
        let mut replay = QsaCache::default();
        indexer
            .append_keys(
                &mut replay,
                &mut prepared,
                &rows[..20],
                0,
                &positions[..5],
                &config,
                &pool,
            )
            .unwrap();
        assert_eq!(
            indexer
                .select(
                    &mut replay,
                    &mut prepared,
                    &rows[20..],
                    5,
                    &positions[5..],
                    &config,
                    &pool
                )
                .unwrap(),
            expected[5..]
        );
        assert_eq!(replay.temporal, full_cache.temporal);
        assert_eq!(replay.starts, full_cache.starts);
        for (&a, &b) in replay
            .raw
            .iter()
            .chain(&replay.pooled)
            .zip(full_cache.raw.iter().chain(&full_cache.pooled))
        {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(
            full_cache.starts,
            [[10, 10, 10, 10], [50, 50, 50, 50], [50, 51, 50, 50]]
        );

        let mut cache = QsaCache::default();
        let mut actual = indexer
            .select(
                &mut cache,
                &mut prepared,
                &rows[..12],
                0,
                &positions[..3],
                &config,
                &pool,
            )
            .unwrap();
        // A rejected chunk can have written the new raw K; retry must overwrite
        // it, including a pool whose first row was in the preceding chunk.
        let mut broken = rows[12..20].to_vec();
        broken[0] = f32::NAN;
        assert!(indexer
            .select(
                &mut cache,
                &mut prepared,
                &broken,
                3,
                &positions[3..5],
                &config,
                &pool
            )
            .is_err());
        actual.extend(
            indexer
                .select(
                    &mut cache,
                    &mut prepared,
                    &rows[12..20],
                    3,
                    &positions[3..5],
                    &config,
                    &pool,
                )
                .unwrap(),
        );
        actual.extend(
            indexer
                .select(
                    &mut cache,
                    &mut prepared,
                    &rows[20..],
                    5,
                    &positions[5..],
                    &config,
                    &pool,
                )
                .unwrap(),
        );
        assert_eq!(actual, expected);
        assert_eq!(cache.pooled, full_cache.pooled);
        assert!(indexer
            .select(
                &mut cache,
                &mut prepared,
                &rows[..4],
                6,
                &[[69, 69, 69, 0]],
                &config,
                &pool
            )
            .is_err());
    }

    #[test]
    fn dense_prefix_includes_an_incomplete_tail_and_ties_are_deterministic() {
        let mut scores = Vec::new();
        let q = [1.0, 0.0];
        // All complete-block scores are zero. At the first sparse row,
        // preserve the older full block; the new full block is no longer tail.
        let k = [-2.0, 0.0, -1.0, 0.0];
        assert!(pick_rows(&q, &k[..2], 2, 1, 4, 7, &mut scores)
            .unwrap()
            .is_empty());
        assert_eq!(
            pick_rows(&q, &k, 2, 1, 4, 8, &mut scores).unwrap(),
            [0, 1, 2, 3]
        );
        assert_eq!(
            pick_rows(&q, &k, 2, 1, 4, 9, &mut scores).unwrap(),
            [0, 1, 2, 3, 8]
        );
    }
}
