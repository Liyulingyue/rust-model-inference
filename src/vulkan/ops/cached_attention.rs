use super::{
    as_u32, f32_region, product, row_dispatch, ArenaRegion, Qwen3Ops, TokenCommands, VulkanContext,
    VulkanError, CACHED_ATTENTION,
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

    fn grids(self, rows: usize, context: &VulkanContext) -> Result<[[u32; 3]; 2], VulkanError> {
        let width = self.kv_heads * self.dim;
        let per_word = 1 + usize::from(self.packed);
        Ok([
            row_dispatch(width.div_ceil(32 * per_word), rows, &context.limits)?,
            row_dispatch(rows, self.heads, &context.limits)?,
        ])
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CachedAttentionRegions {
    pub(crate) q: ArenaRegion,
    pub(crate) new_k: ArenaRegion,
    pub(crate) new_v: ArenaRegion,
    pub(crate) output: ArenaRegion,
    pub(crate) k: ArenaRegion,
    pub(crate) v: ArenaRegion,
    pub(crate) gate: Option<ArenaRegion>,
}

impl Qwen3Ops<'_> {
    /// Append K/V and attend over the causal cache. The query, new key and
    /// value, and optional sigmoid gate are contiguous F32 token rows.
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
        let commands = TokenCommands::begin(self.ops.context)?;
        self.ops
            .record_cached_attention(&commands, self.shape, self.regions, position, rows)?;
        commands.submit_and_wait()?;
        output.copy_from_slice(self.ops.read_f32(self.regions.output, output.len())?);
        // A later layer can fail after this layer succeeded. Replaying that batch
        // at last_start is safe because the ring retains its complete visible span.
        self.last_start = position;
        self.position = position + rows;
        Ok(())
    }
}
