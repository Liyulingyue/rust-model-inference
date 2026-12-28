use super::{
    as_u32, f32_region, product, row_dispatch, ArenaRegion, Qwen3Ops, TokenCommands, VulkanContext,
    VulkanError, CACHED_ATTENTION, GATED_CACHED_ATTENTION, GATED_SHORT_ATTENTION,
};
use crate::core::scratchpad::KvFormat;

#[derive(Clone, Copy)]
pub(crate) struct CachedAttentionShape {
    capacity: usize,
    max_rows: usize,
    window: usize,
    slots: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    packed: bool,
}

impl CachedAttentionShape {
    pub(crate) fn new(
        capacity: usize,
        max_rows: usize,
        window: Option<usize>,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        format: KvFormat,
    ) -> Result<Self, VulkanError> {
        let window = window.unwrap_or(capacity).min(capacity);
        let packed = format == KvFormat::F16;
        if max_rows == 0
            || max_rows > capacity
            || window == 0
            || heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !(1..=128).contains(&dim)
            || capacity > (u32::MAX - 32) as usize
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid cached GQA dimensions".into(),
            ));
        }
        let slots = capacity.min(window.saturating_add(max_rows - 1));
        let cache_elements = product("cached attention KV", &[slots, kv_heads, dim])?;
        // The shader addresses individual elements before converting them to words.
        as_u32(cache_elements, "cached attention KV elements")?;
        if packed && !(kv_heads * dim).is_multiple_of(2) {
            return Err(VulkanError::UnsupportedShape(
                "packed F16 KV rows must be pair aligned".into(),
            ));
        }
        Ok(Self {
            capacity,
            max_rows,
            window,
            slots,
            heads,
            kv_heads,
            dim,
            packed,
        })
    }

    pub(crate) fn cache_words(self) -> usize {
        self.slots * self.kv_heads * self.dim / (1 + usize::from(self.packed))
    }

    /// Whether the heads can use the paired-head partitioned kernel.
    ///
    /// The partitioned kernel handles **pairs** of query heads at once, so
    /// it needs a head width of 128 and an even number of query heads per
    /// KV head. Anything else runs the ordinary kernel.
    pub(crate) fn paired_heads(self) -> bool {
        self.dim == 128 && (self.heads / self.kv_heads).is_multiple_of(2)
    }

    /// The kernel a run with these regions uses.
    ///
    /// The gate and the partials are **independent**: the gate is applied by
    /// whichever kernel runs, and the partials only select the kernel. The
    /// partitioned kernels are the *gated* ones (they apply the gate
    /// themselves), so partials are consulted only when a gate is present.
    pub(crate) fn kernel(self, regions: &CachedAttentionRegions) -> AttentionKernel {
        if regions.gate.is_some() && regions.partials.is_some() && self.paired_heads() {
            AttentionKernel::Paired
        } else {
            AttentionKernel::Ordinary
        }
    }

    /// A maximum of 32 query/partition pairs, each with a value vector,
    /// maximum and denominator per head. Layers can alias this with FFN
    /// scratch because attention has finished before the next projection.
    pub(crate) fn partial_words(self) -> Result<usize, VulkanError> {
        if self.paired_heads() && self.window >= 256 {
            product("partitioned attention", &[32, self.heads, self.dim + 2])
        } else {
            Ok(0)
        }
    }

    fn grids(self, rows: usize, context: &VulkanContext) -> Result<[[u32; 3]; 2], VulkanError> {
        let width = self.kv_heads * self.dim;
        let per_word = 1 + usize::from(self.packed);
        Ok([
            row_dispatch(width.div_ceil(32 * per_word), rows, &context.limits)?,
            row_dispatch(rows, self.heads, &context.limits)?,
        ])
    }
}

/// Which attention kernel a run uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AttentionKernel {
    /// The ordinary per-head kernel. It applies the gate itself.
    Ordinary,
    /// The paired-head partitioned kernel. It applies the gate itself and
    /// needs the partials scratch.
    Paired,
}

#[derive(Clone, Copy)]
pub(crate) struct CachedAttentionRegions {
    pub(crate) q: ArenaRegion,
    pub(crate) new_k: ArenaRegion,
    pub(crate) new_v: ArenaRegion,
    pub(crate) output: ArenaRegion,
    pub(crate) k: ArenaRegion,
    pub(crate) v: ArenaRegion,
    /// A per-(row, head, dim) sigmoid gate. It is applied by the kernel
    /// that runs, so it is **independent** of `partials`: giving a gate
    /// without partials is legal, and the gate is applied either way.
    pub(crate) gate: Option<ArenaRegion>,
    /// Scratch for the paired-head partitioned kernel. It only decides
    /// *which* kernel runs (see [`CachedAttentionShape::paired_heads`]); it
    /// is not a requirement for the gate.
    pub(crate) partials: Option<ArenaRegion>,
}

impl Qwen3Ops<'_> {
    /// Append K/V and attend over the causal cache. The query, new key and
    /// value, and optional sigmoid gate are contiguous F32 token rows.
    ///
    /// **The gate and the partials are independent.** `regions.gate` is a
    /// per-(row, head, dim) sigmoid gate that the kernel applies to the
    /// attention values; `regions.partials` is scratch for the paired-head
    /// partitioned kernel and only decides *which* kernel runs. Giving a
    /// gate **without** partials is legal and correct: the ordinary kernel
    /// applies the gate itself
    /// (`shaders/glsl/cached_attention.comp`: `if (pc.gate_word !=
    /// 0xffffffffu) { … value *= 1.0 / (1.0 + exp(-gate)); }`).
    ///
    /// The partitioned kernel is used only when the caller supplies
    /// partials **and** the shape has paired heads
    /// ([`CachedAttentionShape::paired_heads`]: head width 128 and an even
    /// number of query heads per KV head). With a gate and without
    /// partials, the ordinary kernel runs and the gate is still applied.
    pub(crate) fn record_cached_attention(
        &self,
        commands: &TokenCommands<'_>,
        shape: CachedAttentionShape,
        regions: CachedAttentionRegions,
        position: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        if rows == 0 || rows > shape.max_rows || position > shape.capacity - rows {
            return Err(VulkanError::UnsupportedShape(
                "invalid cached GQA append".into(),
            ));
        }
        let q_count = product("cached attention queries", &[rows, shape.heads, shape.dim])?;
        let kv_count = product(
            "cached attention appended KV",
            &[rows, shape.kv_heads, shape.dim],
        )?;
        let cache_count = shape.cache_words();
        let gate_word = match regions.gate {
            Some(gate) => self.f32_word(gate, q_count, "cached attention gate")?,
            None => u32::MAX,
        };
        let mut push = [
            self.f32_word(regions.q, q_count, "cached attention Q")?,
            self.f32_word(regions.new_k, kv_count, "cached attention new K")?,
            self.f32_word(regions.new_v, kv_count, "cached attention new V")?,
            self.f32_word(regions.output, q_count, "cached attention output")?,
            self.f32_word(regions.k, cache_count, "cached attention K")?,
            self.f32_word(regions.v, cache_count, "cached attention V")?,
            as_u32(position, "cached attention position")?,
            as_u32(shape.slots, "cached attention slots")?,
            as_u32(rows, "cached attention rows")?,
            as_u32(shape.heads, "cached attention Q heads")?,
            as_u32(shape.kv_heads, "cached attention KV heads")?,
            shape.dim as u32,
            shape.window as u32,
            u32::from(shape.packed),
            (1.0 / (shape.dim as f32).sqrt()).to_bits(),
            1,
            gate_word,
            0,
            1,
        ];
        let [append_grid, attention_grid] = shape.grids(rows, self.context)?;
        self.record_linear_dispatch(
            commands,
            CACHED_ATTENTION,
            self.arena_bindings,
            &push,
            append_grid,
        );
        push[15] = 0;
        if let Some(scratch) = regions
            .partials
            .filter(|_| shape.kernel(&regions) == AttentionKernel::Paired)
        {
            // Pick the algorithm by the visible span of each query, so
            // crossing the short-window boundary in a batch gives the same
            // result as appending those rows individually. KV is appended once.
            const SHORT: usize = 128;
            let short = if shape.window <= SHORT {
                rows
            } else {
                SHORT.saturating_sub(position).min(rows)
            };
            if short > 0 {
                push[8] = as_u32(short, "short attention rows")?;
                self.record_linear_dispatch(
                    commands,
                    GATED_SHORT_ATTENTION,
                    self.arena_bindings,
                    &push,
                    row_dispatch(short, shape.heads, &self.context.limits)?,
                );
                if short == rows {
                    return Ok(());
                }
                let offset = as_u32(short * shape.heads * shape.dim, "attention prefix")?;
                for i in [0, 3, 16] {
                    // query, output, gate
                    push[i] = push[i]
                        .checked_add(offset)
                        .ok_or(VulkanError::OutOfMemory)?;
                }
                push[6] += push[8];
                push[8] = as_u32(rows - short, "remaining attention rows")?;
            }
            let rows = rows - short;
            let visible = (position + short + 1).min(shape.window);
            let parts = (visible / SHORT).min(32 / rows).max(1);
            if parts > 1 {
                let words = product(
                    "attention partitions",
                    &[rows, parts, shape.heads, shape.dim + 2],
                )?;
                push[17] = self.f32_word(scratch, words, "gated attention partials")?;
                push[18] = parts as u32;
            }
            let grid = row_dispatch(rows * parts, shape.heads / 2, &self.context.limits)?;
            self.record_linear_dispatch(
                commands,
                GATED_CACHED_ATTENTION,
                self.arena_bindings,
                &push,
                grid,
            );
            if parts > 1 {
                push[15] = 1;
                self.record_linear_dispatch(
                    commands,
                    GATED_CACHED_ATTENTION,
                    self.arena_bindings,
                    &push,
                    row_dispatch(rows, shape.heads, &self.context.limits)?,
                );
            }
            return Ok(());
        }
        self.record_linear_dispatch(
            commands,
            CACHED_ATTENTION,
            self.arena_bindings,
            &push,
            attention_grid,
        );
        Ok(())
    }
}

/// One layer's persistent device KV cache. Scratch regions are sized for the largest
/// append, and a sliding window keeps only the span needed by that entire batch.
pub(crate) struct CachedAttention {
    ops: Qwen3Ops<'static>,
    regions: CachedAttentionRegions,
    shape: CachedAttentionShape,
    position: usize,
    last_start: usize,
}

impl CachedAttention {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        context: &'static VulkanContext,
        capacity: usize,
        max_rows: usize,
        window: Option<usize>,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        format: KvFormat,
    ) -> Result<Self, VulkanError> {
        let shape =
            CachedAttentionShape::new(capacity, max_rows, window, heads, kv_heads, dim, format)?;
        let q_elements = product("cached attention queries", &[max_rows, heads, dim])?;
        let rows_elements = product("cached attention appended KV", &[max_rows, kv_heads, dim])?;
        shape.grids(max_rows, context)?;

        let mut cursor = 0;
        let regions = CachedAttentionRegions {
            q: f32_region(&mut cursor, q_elements)?,
            new_k: f32_region(&mut cursor, rows_elements)?,
            new_v: f32_region(&mut cursor, rows_elements)?,
            output: f32_region(&mut cursor, q_elements)?,
            k: f32_region(&mut cursor, shape.cache_words())?,
            v: f32_region(&mut cursor, shape.cache_words())?,
            gate: None,
            partials: None,
        };
        Ok(Self {
            ops: Qwen3Ops::new_with_size(context, cursor, 1)?,
            regions,
            shape,
            position: 0,
            last_start: 0,
        })
    }

    pub(crate) fn forward(
        &mut self,
        position: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
    ) -> Result<(), VulkanError> {
        let width = self.shape.heads * self.shape.dim;
        let kv_width = self.shape.kv_heads * self.shape.dim;
        let rows = q.len() / width;
        if rows == 0
            || rows > self.shape.max_rows
            || position > self.shape.capacity - rows
            || (position != self.position && position != self.last_start)
            || !q.len().is_multiple_of(width)
            || output.len() != q.len()
            || k.len() != rows * kv_width
            || v.len() != k.len()
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid cached GQA append".into(),
            ));
        }
        self.ops.write_f32(self.regions.q, q)?;
        self.ops.write_f32(self.regions.new_k, k)?;
        self.ops.write_f32(self.regions.new_v, v)?;
        let mut commands = TokenCommands::begin(self.ops.context)?;
        self.ops
            .record_cached_attention(&commands, self.shape, self.regions, position, rows)?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        output.copy_from_slice(self.ops.read_f32(self.regions.output, output.len())?);
        // A later layer can fail after this layer succeeded. Replaying that batch
        // at last_start is safe because the ring retains its complete visible span.
        self.last_start = position;
        self.position = position + rows;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gate and the partials are independent.
    ///
    /// `gate` is applied by whichever kernel runs, so a gate without
    /// partials is legal and the ordinary kernel applies it. `partials`
    /// only selects the partitioned kernel, which needs paired heads.
    ///
    /// This is the contract #405's validation used to deny (it required a
    /// gate to come with partials) and #359 correctly removed. The test
    /// pins the shape of the decision so the next caller cannot read the
    /// old rule off the signature.
    #[test]
    fn the_gate_and_the_partials_are_independent() {
        // dim 128 with two query heads per KV head: paired heads.
        let paired = CachedAttentionShape::new(64, 4, Some(512), 4, 2, 128, KvFormat::F32).unwrap();
        assert!(paired.paired_heads());
        // dim 64: the heads cannot be paired, so the partitioned kernel is
        // not available whatever the caller asks for.
        let narrow = CachedAttentionShape::new(64, 4, Some(512), 4, 2, 64, KvFormat::F32).unwrap();
        assert!(!narrow.paired_heads());

        let region = f32_region(&mut 0, 4).unwrap();
        let regions = |gate, partials| CachedAttentionRegions {
            q: region,
            new_k: region,
            new_v: region,
            output: region,
            k: region,
            v: region,
            gate,
            partials,
        };

        // A gate without partials: the ordinary kernel, and the gate is
        // applied by it.
        assert_eq!(
            paired.kernel(&regions(Some(region), None)),
            AttentionKernel::Ordinary
        );
        // A gate with partials and paired heads: the partitioned kernel.
        assert_eq!(
            paired.kernel(&regions(Some(region), Some(region))),
            AttentionKernel::Paired
        );
        // No gate: the ordinary kernel, even with partials (the partitioned
        // kernels are the gated ones).
        assert_eq!(
            paired.kernel(&regions(None, Some(region))),
            AttentionKernel::Ordinary
        );
        // Heads that cannot be paired: the ordinary kernel.
        assert_eq!(
            narrow.kernel(&regions(Some(region), Some(region))),
            AttentionKernel::Ordinary
        );
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn gated_cached_attention_handles_causal_tails_partitions_and_wrapped_kv() {
        const DIM: usize = 128;
        const HEADS: usize = 4;
        const KV: usize = 2;
        const BATCH: usize = 7;
        let context = crate::vulkan::leaked_test_context();
        for format in [KvFormat::F32, KvFormat::F16] {
            let shape =
                CachedAttentionShape::new(2048, BATCH, Some(519), HEADS, KV, DIM, format).unwrap();
            let mut size = 0;
            let mut regions = CachedAttentionRegions {
                q: f32_region(&mut size, HEADS * DIM * BATCH).unwrap(),
                new_k: f32_region(&mut size, KV * DIM * BATCH).unwrap(),
                new_v: f32_region(&mut size, KV * DIM * BATCH).unwrap(),
                output: f32_region(&mut size, HEADS * DIM * BATCH).unwrap(),
                k: f32_region(&mut size, shape.cache_words()).unwrap(),
                v: f32_region(&mut size, shape.cache_words()).unwrap(),
                gate: Some(f32_region(&mut size, HEADS * DIM * BATCH).unwrap()),
                partials: None,
            };
            let scratch = f32_region(&mut size, shape.partial_words().unwrap()).unwrap();
            let ops = Qwen3Ops::new_with_size(context, size, 1).unwrap();
            let values = |n: usize, seed: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| ((i * seed % 257) as f32 - 128.0) / 79.0)
                    .collect()
            };
            let cache = |seed| -> Vec<f32> {
                let data = values(shape.slots * KV * DIM, seed);
                if shape.packed {
                    data.chunks_exact(2)
                        .map(|pair| {
                            let lo = crate::ops::f32_to_f16(pair[0]) as u32;
                            let hi = crate::ops::f32_to_f16(pair[1]) as u32;
                            f32::from_bits(lo | hi << 16)
                        })
                        .collect()
                } else {
                    data
                }
            };
            ops.write_f32(regions.k, &cache(37)).unwrap();
            ops.write_f32(regions.v, &cache(11)).unwrap();
            ops.write_f32(regions.q, &values(BATCH * HEADS * DIM, 53))
                .unwrap();
            let gate_region = regions.gate.unwrap();
            let gates = values(BATCH * HEADS * DIM, 5);
            ops.write_f32(gate_region, &gates).unwrap();
            ops.write_f32(regions.new_k, &values(BATCH * KV * DIM, 47))
                .unwrap();
            ops.write_f32(regions.new_v, &values(BATCH * KV * DIM, 3))
                .unwrap();
            for (position, rows) in [
                (0, 1),
                (0, 7),
                (124, 7),
                (127, 1),
                (128, 1),
                (190, 7),
                (255, 1),
                (522, 7),
                (1051, 1),
            ] {
                let n = rows * HEADS * DIM;
                let mut run = |gate, partials| {
                    regions.gate = gate;
                    regions.partials = partials;
                    ops.write_f32(regions.output, &vec![f32::NAN; n]).unwrap();
                    let commands = TokenCommands::begin(context).unwrap();
                    ops.record_cached_attention(&commands, shape, regions, position, rows)
                        .unwrap();
                    commands.submit_and_wait().unwrap();
                    ops.read_f32(regions.output, n).unwrap().to_vec()
                };
                // Gate the ordinary cached result independently of the paired kernel.
                let mut reference = run(None, None);
                for (value, gate) in reference.iter_mut().zip(&gates) {
                    *value /= 1.0 + (-gate).exp();
                }
                for partials in [None, Some(scratch)] {
                    let actual = run(Some(gate_region), partials);
                    for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
                        assert!(
                            (a - b).abs() < 5e-6,
                            "{format:?} at {position}, value {i}: {a} vs {b}"
                        );
                    }
                }
                // The gate and the partials are independent: a gate without
                // partials runs the **ordinary** kernel, and the ordinary
                // kernel applies the gate itself. The numbers above already
                // show that (the gated run matches the manually gated
                // reference); this pins *which* kernel ran.
                assert_eq!(
                    shape.kernel(&CachedAttentionRegions {
                        gate: Some(gate_region),
                        partials: None,
                        ..regions
                    }),
                    AttentionKernel::Ordinary,
                    "a gate without partials must run the ordinary kernel"
                );
                assert_eq!(
                    shape.kernel(&CachedAttentionRegions {
                        gate: Some(gate_region),
                        partials: Some(scratch),
                        ..regions
                    }),
                    AttentionKernel::Paired,
                    "a gate with partials runs the partitioned kernel"
                );
            }
            if !shape.packed {
                // Two equally weighted large finite values must not overflow
                // before normalization. A zero gate halves their average.
                regions.partials = Some(scratch);
                ops.write_f32(regions.q, &[0.0; 2 * HEADS * DIM]).unwrap();
                ops.write_f32(regions.gate.unwrap(), &[0.0; 2 * HEADS * DIM])
                    .unwrap();
                ops.write_f32(regions.new_v, &[2e38; 2 * KV * DIM]).unwrap();
                let commands = TokenCommands::begin(context).unwrap();
                ops.record_cached_attention(&commands, shape, regions, 0, 2)
                    .unwrap();
                commands.submit_and_wait().unwrap();
                let out = ops.read_f32(regions.output, 2 * HEADS * DIM).unwrap();
                assert!(out.iter().all(|&x| (x / 1e38 - 1.0).abs() < 1e-5));
            }
        }
    }
}
