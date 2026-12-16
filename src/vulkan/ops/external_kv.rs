use super::{
    as_u32, f32_bytes, row_dispatch, ArenaRegion, GpuBuffer, OperatorBindings, Qwen3Ops,
    TokenCommands, VulkanContext, VulkanError,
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
        )
    }
}

impl Drop for ExternalKv {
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
