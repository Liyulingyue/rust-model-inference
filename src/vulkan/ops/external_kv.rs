use super::{
    as_u32, f32_bytes, row_dispatch, ArenaRegion, AttentionMode, GpuBuffer, OperatorBindings,
    Qwen3Ops, TokenCommands, VulkanContext, VulkanError,
};
use crate::ops::nn::AttentionSpec;

/// Bind one layer's K and V separately from the activation arena. Each
/// descriptor stays below maxStorageBufferRange even when the whole cache
/// exceeds that limit. Only the prefix already written by this request is read.
pub(crate) struct ExternalKv {
    context: &'static VulkanContext,
    buffers: Vec<GpuBuffer>,
    layers: Vec<OperatorBindings>,
    append: usize,
    attention: usize,
    capacity: usize,
    width: usize,
}

fn buffer_bytes(capacity: usize, width: usize, limit: usize) -> Result<usize, VulkanError> {
    let count = capacity
        .checked_mul(width)
        .ok_or(VulkanError::OutOfMemory)?;
    let bytes = f32_bytes(count)?;
    if bytes == 0 || bytes > limit {
        return Err(VulkanError::UnsupportedShape(format!(
            "one F32 KV plane requires {bytes} bytes, exceeding the usable storage buffer range ({limit} bytes)"
        )));
    }
    Ok(bytes)
}

impl ExternalKv {
    pub(crate) fn new(
        ops: &mut Qwen3Ops<'static>,
        layers: usize,
        capacity: usize,
        width: usize,
    ) -> Result<Self, VulkanError> {
        let context = ops.context();
        let bytes = buffer_bytes(capacity, width, context.max_storage_buffer_range())?;
        // The external attention kernel stages the key and value history in
        // its own shared arrays. A device that cannot hold them cannot
        // create the pipeline, so the check comes before the pipeline does.
        let shared = super::online_external_shared_bytes();
        if context.limits.max_compute_shared_memory_size < shared as u32 {
            return Err(VulkanError::UnsupportedShape(format!(
                "external F32 KV attention needs {shared} bytes of workgroup memory"
            )));
        }
        let mut cache = Self {
            context,
            buffers: Vec::new(),
            layers: Vec::with_capacity(layers),
            append: ops.add_shader(include_bytes!(
                "../../../shaders/bin/kv_append_external.spv"
            ))?,
            attention: ops.add_shader(include_bytes!(
                "../../../shaders/bin/attention_online_external.spv"
            ))?,
            capacity,
            width,
        };
        let discrete = context.is_discrete();
        let allocate = || unsafe {
            if discrete {
                context.alloc_device_buffer(bytes)
            } else {
                // Integrated devices can expose a small dedicated heap and a
                // larger host-visible heap that shaders can address directly.
                context.allocate_session_buffer(bytes)
            }
        };
        for _ in 0..layers {
            // No zero fill is needed. Append writes both planes before the
            // corresponding prefix becomes visible to attention.
            let k = allocate()?;
            cache.buffers.push(k);
            let v = allocate()?;
            cache.buffers.push(v);
            cache.layers.push(ops.bind_buffers(&[k, v])?);
        }
        Ok(cache)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_append(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        layer: usize,
        position: usize,
        rows: usize,
        k: ArenaRegion,
        v: ArenaRegion,
    ) -> Result<(), VulkanError> {
        if rows == 0
            || position
                .checked_add(rows)
                .is_none_or(|end| end > self.capacity)
        {
            return Err(VulkanError::UnsupportedShape(
                "external F32 KV append exceeds capacity".into(),
            ));
        }
        let count = rows * self.width;
        let push = [
            ops.f32_word(k, count, "new K")?,
            ops.f32_word(v, count, "new V")?,
            as_u32(position * self.width, "KV append offset")?,
            as_u32(count, "KV append count")?,
        ];
        let dispatch = row_dispatch(count.div_ceil(64), 1, &self.context.limits)?;
        ops.record_custom(
            commands,
            self.append,
            Some(self.layers[layer]),
            &push,
            dispatch,
        )
    }

    pub(crate) fn record_attention(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        layer: usize,
        q: ArenaRegion,
        output: ArenaRegion,
        spec: AttentionSpec,
    ) -> Result<(), VulkanError> {
        let unused = ArenaRegion { offset: 0, size: 0 };
        ops.record_online_attention_impl(
            commands,
            q,
            unused,
            unused,
            output,
            spec,
            0,
            0,
            // The external kernel has no token-distance band.
            0,
            // The external kernel reads neither the Q stride nor the F16
            // flags; its push block stops at the grid.
            0,
            false,
            false,
            Some((self.attention, self.layers[layer])),
            // The external kernel has one batch: its keys and values live in
            // their own buffers, not in the arena's batches.
            false,
        )
    }
}

impl Drop for ExternalKv {
    fn drop(&mut self) {
        let _ = unsafe { self.context.destroy_completed_buffers(&self.buffers) };
    }
}

/// The dense sessions' KV cache, kept out of the activation arena.
///
/// The arena is one storage buffer, and Vulkan caps how large a single
/// storage buffer may be (`maxStorageBufferRange`). The cache grows with the
/// session's capacity, so a long context does not fit in the arena: the
/// cache moves out of it, one buffer per layer, and each of those stays
/// below the cap.
///
/// A layer's buffer holds that layer's keys and then its values, in the
/// layout the arena holds them in -- the values packed two F16 per word when
/// the session's cache is F16 -- so the attention reads the same values it
/// would have read from the arena, and the two paths agree bit for bit.
pub(crate) struct ExternalKvCache {
    context: &'static VulkanContext,
    buffers: Vec<GpuBuffer>,
    layers: Vec<OperatorBindings>,
    append: usize,
    scores: usize,
    values: usize,
    values_f32: usize,
    capacity: usize,
    /// The values of one token: the KV heads' widths.
    width: usize,
    /// The values' word offset inside a layer's buffer.
    values_offset: usize,
    /// The bytes one layer's buffer holds.
    bytes: usize,
    kv_is_f16: bool,
}

impl ExternalKvCache {
    pub(crate) fn new(
        ops: &mut Qwen3Ops<'static>,
        layers: usize,
        capacity: usize,
        width: usize,
        kv_is_f16: bool,
    ) -> Result<Self, VulkanError> {
        let context = ops.context();
        let value_bytes = if kv_is_f16 { 2 } else { 4 };
        // Both planes: the keys first, the values after them.
        let values = capacity
            .checked_mul(width)
            .ok_or(VulkanError::OutOfMemory)?;
        let bytes = values
            .checked_mul(2 * value_bytes)
            .ok_or(VulkanError::OutOfMemory)?;
        let limit = context.max_storage_buffer_range();
        if bytes == 0 || bytes > limit {
            return Err(VulkanError::UnsupportedShape(format!(
                "one KV layer requires {bytes} bytes, exceeding the usable storage buffer range ({limit} bytes)"
            )));
        }
        // The values start after the keys. The keys are a whole number of
        // words, so the values start on a word boundary too.
        let values_offset = values * value_bytes / 4;
        let mut cache = Self {
            context,
            buffers: Vec::new(),
            layers: Vec::with_capacity(layers),
            append: ops
                .shared_shader(include_bytes!("../../../shaders/bin/kv_write_external.spv"))?,
            scores: ops.shared_shader(include_bytes!(
                "../../../shaders/bin/attention_scores_external.spv"
            ))?,
            values: ops.shared_shader(include_bytes!(
                "../../../shaders/bin/attention_values_external.spv"
            ))?,
            values_f32: ops.shared_shader(include_bytes!(
                "../../../shaders/bin/attention_values_f32_external.spv"
            ))?,
            capacity,
            width,
            values_offset,
            bytes,
            kv_is_f16,
        };
        let discrete = context.is_discrete();
        let allocate = || unsafe {
            if discrete {
                context.alloc_device_buffer(bytes)
            } else {
                // Integrated devices can expose a small dedicated heap and a
                // larger host-visible heap that shaders can address directly.
                context.allocate_session_buffer(bytes)
            }
        };
        for _ in 0..layers {
            // No zero fill is needed. The write fills a row before the
            // attention can see it.
            let buffer = allocate()?;
            cache.buffers.push(buffer);
            // The arena at binding zero, the layer's cache at binding one.
            cache.layers.push(ops.bind_buffers(&[buffer])?);
        }
        Ok(cache)
    }

    /// The bytes one layer's cache holds.
    pub(crate) fn layer_bytes(capacity: usize, width: usize, kv_is_f16: bool) -> usize {
        let value_bytes = if kv_is_f16 { 2 } else { 4 };
        capacity
            .saturating_mul(width)
            .saturating_mul(2 * value_bytes)
    }

    /// Write the chunk's keys and values into the layer's cache.
    ///
    /// The rows just written also go to the arena's delta, which the host
    /// reads back to keep its shadow cache in step with the device's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_append(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        layer: usize,
        position: usize,
        rows: usize,
        k: ArenaRegion,
        v: ArenaRegion,
        delta_k: ArenaRegion,
        delta_v: ArenaRegion,
        source_stride: usize,
    ) -> Result<(), VulkanError> {
        let layer_count = self.layers.len();
        if layer >= layer_count
            || rows == 0
            || position
                .checked_add(rows)
                .is_none_or(|end| end > self.capacity)
            || self.width == 0
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid external KV write layer={layer}/{layer_count} position={position}/{} width={}",
                self.capacity, self.width
            )));
        }
        let kv_count = self.width;
        let delta_count = layer_count
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        let bindings = self.layers[layer];
        bindings.require(0, self.bytes, "external KV cache")?;
        let push = [
            ops.f32_rows_word(k, rows, kv_count, kv_count, "new K")?,
            ops.f32_rows_word(v, rows, kv_count, kv_count, "new V")?,
            // The keys are the buffer's first plane.
            0,
            as_u32(self.values_offset, "external KV values")?,
            if self.kv_is_f16 {
                ops.f16_rows_word(delta_k, 1, delta_count, delta_count, "K delta")?
            } else {
                ops.f32_rows_word(delta_k, 1, delta_count, delta_count, "K delta")?
            },
            if self.kv_is_f16 {
                ops.f16_rows_word(delta_v, 1, delta_count, delta_count, "V delta")?
            } else {
                ops.f32_rows_word(delta_v, 1, delta_count, delta_count, "V delta")?
            },
            as_u32(layer, "KV layer")?,
            as_u32(position, "KV position")?,
            as_u32(self.capacity, "KV capacity")?,
            as_u32(kv_count, "KV width")?,
            as_u32(rows, "KV rows")?,
            as_u32(source_stride, "KV source stride")?,
            u32::from(self.kv_is_f16),
        ];
        // A packed cache holds two values per word, so half as many threads
        // are needed and each of them writes a whole word.
        let per_group = if self.kv_is_f16 { 128 } else { 64 };
        let dispatch = row_dispatch(kv_count.div_ceil(per_group), rows, &self.context.limits)?;
        ops.record_custom(commands, self.append, Some(bindings), &push, dispatch)
    }

    /// The decoder's attention over the layer's cache.
    ///
    /// The scores, the softmax and the values are the three kernels the
    /// arena path runs, with the cache read from the layer's buffer instead
    /// of the arena. The reductions are the ones the arena path uses, so the
    /// two paths compute the same numbers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_attention(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        layer: usize,
        q: ArenaRegion,
        scores: ArenaRegion,
        output: ArenaRegion,
        base_position: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
        mode: AttentionMode,
    ) -> Result<(), VulkanError> {
        let layer_count = self.layers.len();
        let sequence_length = base_position
            .checked_add(rows)
            .ok_or(VulkanError::OutOfMemory)?;
        if rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "empty attention chunk".into(),
            ));
        }
        super::validate_attention_shape(
            layer,
            layer_count,
            sequence_length,
            self.capacity,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        let q_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let score_count = q_heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        let output_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let bindings = self.layers[layer];
        bindings.require(0, self.bytes, "external KV cache")?;
        let scores_push = [
            ops.f32_rows_word(q, rows, q_count, q_count, "attention query")?,
            // The keys are the buffer's first plane.
            0,
            ops.f32_rows_word(scores, rows, score_count, score_count, "attention scores")?,
            as_u32(layer, "attention layer")?,
            as_u32(sequence_length, "attention sequence length")?,
            as_u32(self.capacity, "attention capacity")?,
            as_u32(q_heads, "attention Q heads")?,
            as_u32(kv_heads, "attention KV heads")?,
            as_u32(head_dim, "attention head dimension")?,
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
            as_u32(base_position, "attention base position")?,
            as_u32(rows, "attention rows")?,
            // 0 keeps the decoder's causal limit.
            0,
            mode.reduction(head_dim),
            u32::from(self.kv_is_f16),
        ];
        let dispatch = row_dispatch(score_count.div_ceil(64), rows, &self.context.limits)?;
        ops.record_custom(
            commands,
            self.scores,
            Some(bindings),
            &scores_push,
            dispatch,
        )?;
        ops.record_softmax_rows(commands, scores, q_heads, base_position, rows, false)?;
        // The decoder's values reduce over zero-padded 256-lane CPU buffers.
        let reduction = mode.reduction(256);
        let values_push = [
            ops.f32_rows_word(
                scores,
                rows,
                score_count,
                score_count,
                "attention probabilities",
            )?,
            as_u32(self.values_offset, "external KV values")?,
            ops.f32_rows_word(output, rows, output_count, output_count, "attention output")?,
            as_u32(layer, "attention layer")?,
            as_u32(sequence_length, "attention sequence length")?,
            as_u32(self.capacity, "attention capacity")?,
            as_u32(q_heads, "attention Q heads")?,
            as_u32(kv_heads, "attention KV heads")?,
            as_u32(head_dim, "attention head dimension")?,
            as_u32(base_position, "attention base position")?,
            as_u32(rows, "attention rows")?,
            0,
            reduction,
            u32::from(self.kv_is_f16),
        ];
        // Mode 0 is a plain compensated F32 sum, which has its own kernel.
        let pipeline = if reduction == 0 {
            self.values_f32
        } else {
            self.values
        };
        let dispatch = row_dispatch(output_count.div_ceil(64), rows, &self.context.limits)?;
        ops.record_custom(commands, pipeline, Some(bindings), &values_push, dispatch)
    }
}

impl Drop for ExternalKvCache {
    fn drop(&mut self) {
        let _ = unsafe { self.context.destroy_completed_buffers(&self.buffers) };
    }
}

#[test]
fn full_paddleocr_context_fits_per_plane_and_rejects_a_smaller_limit() {
    let bytes = buffer_bytes(131_072, 2 * 128, u32::MAX as usize).unwrap();
    assert_eq!(bytes, 128 * 1024 * 1024);
    assert!(36u64 * bytes as u64 > u64::from(u32::MAX));
    assert!(buffer_bytes(131_072, 2 * 128, bytes - 1).is_err());
    assert!(buffer_bytes(usize::MAX, 2 * 128, bytes).is_err());
}

#[test]
#[ignore = "requires a Vulkan device"]
fn external_kv_matches_in_arena_attention_at_last_slot_and_after_reset() {
    use super::f32_region;

    const CAPACITY: usize = 5;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const DIM: usize = 32;
    const KV_WIDTH: usize = KV_HEADS * DIM;
    const Q_WIDTH: usize = HEADS * DIM;
    let context = crate::vulkan::leaked_test_context();
    let mut cursor = 0;
    let [q, cache_k, cache_v, output] =
        [Q_WIDTH, CAPACITY * KV_WIDTH, CAPACITY * KV_WIDTH, Q_WIDTH]
            .map(|count| f32_region(&mut cursor, count).unwrap());
    let staging = q.size + cache_k.size + cache_v.size;
    let mut ops = Qwen3Ops::new_resident(context, cursor, 3, staging).unwrap();
    let cache = ExternalKv::new(&mut ops, 2, CAPACITY, KV_WIDTH).unwrap();
    let check = |layer: usize, prefix: usize, base: usize, seed: usize| {
        let key: Vec<_> = (0..prefix * KV_WIDTH)
            .map(|i| ((i + 13 * seed) % 31) as f32 / 31.0 - 0.5)
            .collect();
        let value: Vec<_> = (0..prefix * KV_WIDTH)
            .map(|i| ((3 * i + 19 * seed) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let query: [f32; Q_WIDTH] = std::array::from_fn(|i| (i % 19) as f32 / 5.0 - 1.0);
        let offset = base * KV_WIDTH * size_of::<f32>();
        let spec = AttentionSpec {
            query_tokens: 1,
            key_tokens: prefix,
            query_heads: HEADS,
            key_value_heads: KV_HEADS,
            head_dim: DIM,
            causal: true,
            scale: (DIM as f32).sqrt().recip(),
        };
        let commands = TokenCommands::begin(context).unwrap();
        // The prior append has filled the earlier external cache rows when
        // base is nonzero. The scratch K/V holds the same full prefix.
        for (region, staging, values) in [
            (q, 0, query.as_slice()),
            (cache_k, q.size, &key),
            (cache_v, q.size + cache_k.size, &value),
        ] {
            ops.record_host_write_f32(&commands, region, staging, values)
                .unwrap();
        }
        let k = cache_k.shifted(offset);
        let v = cache_v.shifted(offset);
        assert!(cache
            .record_append(&ops, &commands, layer, CAPACITY, 1, k, v)
            .is_err());
        cache
            .record_append(&ops, &commands, layer, base, prefix - base, k, v)
            .unwrap();
        cache
            .record_attention(&ops, &commands, layer, q, output, spec)
            .unwrap();
        let mut actual = [0.0; Q_WIDTH];
        ops.submit_read_f32(commands, output, &mut actual).unwrap();

        let commands = TokenCommands::begin(context).unwrap();
        ops.record_online_attention(
            &commands,
            q,
            cache_k,
            cache_v,
            output,
            spec,
            0,
            0,
            spec.query_heads * spec.head_dim,
            false,
            false,
        )
        .unwrap();
        let mut expected = [0.0; Q_WIDTH];
        ops.submit_read_f32(commands, output, &mut expected)
            .unwrap();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-6, "{actual} vs {expected}");
        }
    };
    check(0, CAPACITY - 1, 0, 1);
    check(1, CAPACITY - 1, 0, 2);
    check(0, CAPACITY, CAPACITY - 1, 1);
    check(1, CAPACITY, CAPACITY - 1, 2);
    // A new request overwrites a different, shorter prefix at slot zero.
    check(0, 2, 0, 3);
}

#[test]
fn the_external_cache_holds_both_planes_in_one_layer_buffer() {
    // A layer's buffer holds its keys and then its values, so the values
    // start after the keys, on a word boundary.
    assert_eq!(ExternalKvCache::layer_bytes(8, 16, true), 8 * 16 * 4);
    assert_eq!(ExternalKvCache::layer_bytes(8, 16, false), 8 * 16 * 8);
    // The F16 cache is half the size of the F32 one.
    assert_eq!(
        ExternalKvCache::layer_bytes(8, 16, true) * 2,
        ExternalKvCache::layer_bytes(8, 16, false)
    );
}

/// The external cache and the arena hold the same values, and the attention
/// over them computes the same numbers.
#[test]
#[ignore = "requires a Vulkan device"]
fn external_kv_cache_matches_the_arena_attention() {
    use super::{ArenaLayout, KvPlacement};

    const CAPACITY: usize = 5;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const DIM: usize = 32;
    const KV_WIDTH: usize = KV_HEADS * DIM;
    const Q_WIDTH: usize = HEADS * DIM;
    const LAYERS: usize = 2;
    const ROWS: usize = 1;
    const LAYER: usize = 1;

    let context = crate::vulkan::leaked_test_context();
    let layout = ArenaLayout::build_rows_with_attention(
        Q_WIDTH,
        Q_WIDTH,
        HEADS,
        KV_HEADS,
        DIM,
        64,
        LAYERS,
        CAPACITY,
        ROWS,
        0,
        false,
        KvPlacement::Arena,
        true,
    )
    .unwrap();
    let mut ops = Qwen3Ops::new_with_size(context, layout.total_size(), 8).unwrap();
    let cache = ExternalKvCache::new(&mut ops, LAYERS, CAPACITY, KV_WIDTH, true).unwrap();

    let key: Vec<f32> = (0..KV_WIDTH)
        .map(|i| (i % 31) as f32 / 31.0 - 0.5)
        .collect();
    let value: Vec<f32> = (0..KV_WIDTH)
        .map(|i| (i % 17) as f32 / 17.0 - 0.5)
        .collect();
    let query: Vec<f32> = (0..Q_WIDTH).map(|i| (i % 19) as f32 / 19.0 - 0.5).collect();

    // The arena's cache: the keys and the values go to the arena.
    let commands = TokenCommands::begin(context).unwrap();
    ops.record_host_write_f32(&commands, layout.q, 0, &query)
        .unwrap();
    ops.record_host_write_f32(&commands, layout.k, 0, &key)
        .unwrap();
    ops.record_host_write_f32(&commands, layout.v, 0, &value)
        .unwrap();
    ops.record_kv_write_rows(
        &commands,
        layout.k,
        layout.v,
        layout.kv_k,
        layout.kv_v,
        layout.kv_delta_k,
        layout.kv_delta_v,
        LAYER,
        0,
        LAYERS,
        CAPACITY,
        KV_WIDTH,
        ROWS,
        KV_WIDTH,
        true,
    )
    .unwrap();
    ops.record_attention_rows(
        &commands,
        layout.q,
        layout.kv_k,
        layout.kv_v,
        layout.scores,
        layout.attn,
        true,
        LAYER,
        LAYERS,
        0,
        CAPACITY,
        HEADS,
        KV_HEADS,
        DIM,
        ROWS,
        AttentionMode::PreparedF16,
    )
    .unwrap();
    let mut arena_output = [0.0; Q_WIDTH];
    ops.submit_read_f32(commands, layout.attn, &mut arena_output)
        .unwrap();
    let arena_delta = ops
        .read_f16(layout.kv_delta_k, LAYERS * ROWS * KV_WIDTH)
        .unwrap();

    // The external cache: the same keys and the same values, in the layer's
    // own buffer.
    let commands = TokenCommands::begin(context).unwrap();
    ops.record_host_write_f32(&commands, layout.q, 0, &query)
        .unwrap();
    ops.record_host_write_f32(&commands, layout.k, 0, &key)
        .unwrap();
    ops.record_host_write_f32(&commands, layout.v, 0, &value)
        .unwrap();
    cache
        .record_append(
            &ops,
            &commands,
            LAYER,
            0,
            ROWS,
            layout.k,
            layout.v,
            layout.kv_delta_k,
            layout.kv_delta_v,
            KV_WIDTH,
        )
        .unwrap();
    cache
        .record_attention(
            &ops,
            &commands,
            LAYER,
            layout.q,
            layout.scores,
            layout.attn,
            0,
            HEADS,
            KV_HEADS,
            DIM,
            ROWS,
            AttentionMode::PreparedF16,
        )
        .unwrap();
    let mut cache_output = [0.0; Q_WIDTH];
    ops.submit_read_f32(commands, layout.attn, &mut cache_output)
        .unwrap();
    let cache_delta = ops
        .read_f16(layout.kv_delta_k, LAYERS * ROWS * KV_WIDTH)
        .unwrap();

    for (arena, cache) in arena_output.into_iter().zip(cache_output) {
        assert_eq!(arena.to_bits(), cache.to_bits(), "{arena} vs {cache}");
    }
    // The delta the host reads back is the same on both paths.
    for (arena, cache) in arena_delta.into_iter().zip(cache_delta) {
        assert_eq!(arena.to_bits(), cache.to_bits(), "{arena} vs {cache}");
    }
}
