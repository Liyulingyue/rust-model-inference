//! FLUNG's device graph: arena layout and memory budget.
//!
//! The recording side of the graph lives here too: one denoise step is meant
//! to be recorded into a single command buffer so the 34 layers never leave
//! the device. This module owns the parts that can be checked without a
//! device — the region layout and the VRAM budget — because those are what
//! decides whether the graph fits on an 8 GB card at all.
//!
//! The op-by-op mapping is documented in
//! `docs/develop/FLUNG_GPU_GRAPH.md`.

use super::ops::ArenaRegion;

const ALIGNMENT: usize = 16;

/// The shape of one FLUNG block on the device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FlungGraphConfig {
    pub(crate) d_model: usize,
    pub(crate) depth: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) mlp_hidden: usize,
    pub(crate) vocab: usize,
    /// Rows in one block: 128 for a full block, fewer for the tail.
    pub(crate) rows: usize,
    /// Cached tokens per layer: the prompt plus every committed block.
    pub(crate) context: usize,
}

impl FlungGraphConfig {
    pub(crate) fn validate(self) -> Result<(), String> {
        let widths = [
            self.d_model,
            self.depth,
            self.n_heads,
            self.head_dim,
            self.mlp_hidden,
            self.vocab,
            self.rows,
            self.context,
        ];
        if widths.iter().any(|width| *width == 0) {
            return Err("FLUNG graph dimensions must be nonzero".into());
        }
        if self.n_heads * self.head_dim != self.d_model {
            return Err(format!(
                "FLUNG graph heads {} x head_dim {} != d_model {}",
                self.n_heads, self.head_dim, self.d_model
            ));
        }
        if self.rows > self.context {
            return Err(format!(
                "FLUNG graph rows {} exceed the cache context {}",
                self.rows, self.context
            ));
        }
        Ok(())
    }

    /// The widest input any projection takes, in elements. The Q8 activation
    /// scratch has to cover it.
    fn max_projection_width(self) -> usize {
        (2 * self.d_model).max(self.mlp_hidden)
    }
}

/// Every region one denoise step needs.
#[derive(Clone, Copy)]
pub(crate) struct FlungArenaLayout {
    pub(crate) x: ArenaRegion,
    pub(crate) h: ArenaRegion,
    pub(crate) h1: ArenaRegion,
    pub(crate) h2: ArenaRegion,
    pub(crate) qkv: ArenaRegion,
    pub(crate) attn: ArenaRegion,
    pub(crate) proj: ArenaRegion,
    pub(crate) gate_up: ArenaRegion,
    pub(crate) gated: ArenaRegion,
    pub(crate) down: ArenaRegion,
    pub(crate) logits: ArenaRegion,
    pub(crate) scores: ArenaRegion,
    pub(crate) rope: ArenaRegion,
    pub(crate) cache_k: ArenaRegion,
    pub(crate) cache_v: ArenaRegion,
    pub(crate) q8: ArenaRegion,
    pub(crate) q8_scales: ArenaRegion,
    pub(crate) q4_1_sums: ArenaRegion,
    pub(crate) q8k: ArenaRegion,
    pub(crate) q8k_scales: ArenaRegion,
    pub(crate) bytes: usize,
}

/// The VRAM the graph needs on top of the weights that stay resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlungBudget {
    /// Arena bytes: activations, logits, the KV cache and the matmul scratch.
    pub(crate) arena_bytes: usize,
    /// The KV cache on its own, which is the part that grows with context.
    pub(crate) kv_bytes: usize,
}

struct LayoutBuilder {
    cursor: usize,
}

impl LayoutBuilder {
    fn new() -> Self {
        Self { cursor: 0 }
    }

    fn region(&mut self, elements: usize) -> Result<ArenaRegion, String> {
        let size = elements
            .checked_mul(4)
            .ok_or("FLUNG graph region size overflow")?;
        let offset = self
            .cursor
            .checked_add(ALIGNMENT - 1)
            .ok_or("FLUNG graph arena overflow")?
            & !(ALIGNMENT - 1);
        self.cursor = offset
            .checked_add(size)
            .ok_or("FLUNG graph arena overflow")?;
        Ok(ArenaRegion { offset, size })
    }

    fn bytes(&self) -> usize {
        self.cursor
    }
}

/// BlockQ8K is one F32 scale plus 256 int8 codes and 16 int16 block sums.
const BLOCK_Q8K_BYTES: usize = 4 + 256 + 32;

/// Lay the graph's regions out in the order the step uses them.
pub(crate) fn plan(config: FlungGraphConfig) -> Result<(FlungArenaLayout, FlungBudget), String> {
    config.validate()?;
    let d = config.d_model;
    let rows = config.rows;
    let mut builder = LayoutBuilder::new();

    let x = builder.region(rows * d)?;
    let h = builder.region(rows * d)?;
    let h1 = builder.region(rows * d)?;
    let h2 = builder.region(rows * d)?;
    let qkv = builder.region(rows * 3 * d)?;
    let attn = builder.region(rows * d)?;
    let proj = builder.region(rows * d)?;
    let gate_up = builder.region(rows * 2 * config.mlp_hidden)?;
    let gated = builder.region(rows * config.mlp_hidden)?;
    let down = builder.region(rows * d)?;
    let logits = builder.region(rows * config.vocab)?;
    // One score row per query token: every head against every cached key.
    let scores = builder.region(rows * config.n_heads * config.context)?;
    // The (cos, sin) table the interleaved RoPE kernel reads.
    let rope = builder.region(config.context * config.head_dim)?;
    // The KV cache keeps every layer in one region, laid out as
    // [layer][context][d_model] so the cache write shader can address a
    // layer slot with its `layer` push constant.
    let cache_k = builder.region(config.depth * config.context * d)?;
    let cache_v = builder.region(config.depth * config.context * d)?;
    // Matmul scratch: the Q8 activation buffer, its scales, and the K-quant
    // variants the shared recorder still asks for.
    let width = config.max_projection_width();
    let q8 = builder.region(rows * width)?;
    let blocks = width.div_ceil(32);
    let q8_scales = builder.region(rows * blocks)?;
    let q4_1_sums = builder.region(rows * blocks)?;
    let k_blocks = width.div_ceil(256);
    let q8k = builder.region(rows * k_blocks * BLOCK_Q8K_BYTES / 4)?;
    // The Q8_K path keeps 16 F16 scales per 256-value block.
    let q8k_scales = builder.region(rows * k_blocks * 8)?;

    let bytes = builder.bytes();
    let kv_bytes = cache_k.size + cache_v.size;
    Ok((
        FlungArenaLayout {
            x,
            h,
            h1,
            h2,
            qkv,
            attn,
            proj,
            gate_up,
            gated,
            down,
            logits,
            scores,
            rope,
            cache_k,
            cache_v,
            q8,
            q8_scales,
            q4_1_sums,
            q8k,
            q8k_scales,
            bytes,
        },
        FlungBudget {
            arena_bytes: bytes,
            kv_bytes,
        },
    ))
}

/// What the whole graph costs in VRAM, and whether it fits.
///
/// `resident_bytes` is what the weights and the normalized embedding table
/// already hold on the device; the graph adds its arena on top of that.
pub(crate) fn fits(
    budget: FlungBudget,
    resident_bytes: usize,
    device_bytes: usize,
) -> Result<(), String> {
    let total = budget
        .arena_bytes
        .checked_add(resident_bytes)
        .ok_or("FLUNG graph budget overflow")?;
    if total > device_bytes {
        return Err(format!(
            "FLUNG device graph needs {total} bytes (arena {} + resident {resident_bytes}) \
             but the device has {device_bytes}",
            budget.arena_bytes
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(rows: usize, context: usize) -> FlungGraphConfig {
        FlungGraphConfig {
            d_model: 3584,
            depth: 34,
            n_heads: 56,
            head_dim: 64,
            mlp_hidden: 9600,
            vocab: 151936,
            rows,
            context,
        }
    }

    #[test]
    fn every_region_is_aligned_and_inside_the_arena() {
        let (layout, budget) = plan(config(128, 141)).unwrap();
        let regions = [
            layout.x,
            layout.h,
            layout.h1,
            layout.h2,
            layout.qkv,
            layout.attn,
            layout.proj,
            layout.gate_up,
            layout.gated,
            layout.down,
            layout.logits,
            layout.scores,
            layout.rope,
            layout.cache_k,
            layout.cache_v,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_sums,
            layout.q8k,
            layout.q8k_scales,
        ];
        for region in regions {
            assert_eq!(region.offset % ALIGNMENT, 0, "offset {}", region.offset);
            assert!(
                region.offset + region.size <= budget.arena_bytes,
                "region {}..{} exceeds the arena",
                region.offset,
                region.offset + region.size
            );
        }
        assert_eq!(layout.bytes, budget.arena_bytes);
    }

    #[test]
    fn the_q4_graph_fits_an_eight_gib_card() {
        let (_, budget) = plan(config(128, 141)).unwrap();
        // Q4_0 weights (4.8 GB) plus the normalized embedding table (1.09 GB).
        let resident = 5_900_000_000usize;
        let device = 8_000_000_000usize;
        assert!(budget.arena_bytes < 400_000_000, "{}", budget.arena_bytes);
        fits(budget, resident, device).unwrap();
    }

    #[test]
    fn a_long_context_outgrows_the_card() {
        let (_, budget) = plan(config(128, 4096)).unwrap();
        assert!(budget.kv_bytes > 3_000_000_000, "{}", budget.kv_bytes);
        let resident = 5_900_000_000usize;
        let device = 8_000_000_000usize;
        let error = fits(budget, resident, device).unwrap_err();
        assert!(error.contains("FLUNG device graph needs"), "{error}");
    }

    #[test]
    fn a_block_that_does_not_fit_its_cache_is_rejected() {
        assert!(plan(config(64, 64)).is_ok());
        let bad = FlungGraphConfig {
            rows: 128,
            ..config(128, 64)
        };
        assert!(plan(bad).is_err());
    }
}
