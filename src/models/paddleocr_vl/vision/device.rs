//! The vision encoder and projector share one arena and a bounded submission
//! schedule. The request cache owns immutable uploads across image sizes.
use super::super::input::{MAX_PATCH_ROWS, MIN_PATCH_ROWS, PATCH_VALUES};
use super::{
    trace, vision_rope, Block, DeviceCache, Grid, Vision, DIM, HEADS, HIDDEN, MERGED_WIDTH, MLP,
    POSITION_SIDE, WIDTH,
};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::ops::nn::{AttentionSpec, Linear};
use crate::vulkan::dense::{ResidentLinear, UploadedBuffers};
use crate::vulkan::ops::{
    require_online_attention, ArenaRegion, OperatorBindings, Qwen3Ops, TokenCommands,
};
use crate::vulkan::{VulkanContext, VulkanError};

type Result<T> = std::result::Result<T, VulkanError>;

const SCOPE: &str = "paddleocr_vl.vision";
const LAYOUT: &[u8] = include_bytes!("../../../../shaders/bin/paddleocr_vl_vision.spv");
const NORM: &[u8] = include_bytes!("../../../../shaders/bin/usvg_vision_norm.spv");
const ERF_GELU: &[u8] = include_bytes!("../../../../shaders/bin/bias_gelu.spv");
const ROW_BYTES: usize = (2 * WIDTH + MLP + DIM) * size_of::<f32>();

fn word(region: ArenaRegion) -> u32 {
    (region.offset / size_of::<f32>()) as u32
}

fn region(cursor: &mut usize, count: usize) -> ArenaRegion {
    let region = ArenaRegion {
        offset: *cursor,
        size: count * size_of::<f32>(),
    };
    *cursor = region.end();
    region
}

fn layout_capacity(storage_range: usize, constants_bytes: usize) -> Result<usize> {
    let rows = (storage_range.saturating_sub(constants_bytes) / ROW_BYTES).min(MAX_PATCH_ROWS);
    let rows = rows / 4 * 4;
    if rows < MIN_PATCH_ROWS {
        return Err(VulkanError::UnsupportedShape(
            "device storage limit cannot hold a PaddleOCR-VL vision arena".into(),
        ));
    }
    Ok(rows)
}

fn check_grid(grid: Grid, patch_values: usize, capacity: usize) -> Result<usize> {
    let rows = grid
        .h
        .checked_mul(grid.w)
        .filter(|&rows| rows > 0 && rows <= capacity);
    match rows {
        Some(rows) if grid.h.is_multiple_of(2) && grid.w.is_multiple_of(2)
            && patch_values == rows * PATCH_VALUES => Ok(rows),
        _ => Err(VulkanError::UnsupportedShape(format!(
            "PaddleOCR-VL grid {}x{} with {} patch values does not fit a {capacity}-patch vision arena",
            grid.h, grid.w, patch_values
        ))),
    }
}

fn constants_len(vision: &Vision<'_>) -> usize {
    vision.positions.len()
        + (vision.blocks.len() * 2 + 2) * WIDTH * 2
        + vision.projections().map(Linear::n_out).sum::<usize>()
}

fn validate(vision: &Vision<'_>, context: &VulkanContext) -> Result<usize> {
    require_online_attention(context)?;
    for linear in vision.projections() {
        let binding = linear.weight_only_binding();
        ResidentLinear::validate(context, binding.weight, binding.mode)?;
    }
    layout_capacity(
        context.max_storage_buffer_range(),
        constants_len(vision) * size_of::<f32>(),
    )
}

pub(super) fn validate_device(vision: &Vision<'_>, context: &VulkanContext) -> Result<()> {
    validate(vision, context).map(|_| ())
}

pub(super) fn encode(
    vision: &Vision<'_>,
    cache: &mut DeviceCache,
    context: &'static VulkanContext,
    policy: ComputePolicy,
    grid: Grid,
    patches: &[f32],
) -> Result<Vec<f32>> {
    let timing = std::env::var_os("RMI_COMPUTE_TRACE").is_some();
    if cache.graph.is_none() {
        let capacity = validate(vision, context)?;
        let rows = check_grid(grid, patches.len(), capacity)?;
        let before = timing.then(|| (std::time::Instant::now(), context.compute_stats()));
        cache.graph = Some(Box::new(Graph::new(vision, context, capacity)?));
        if let Some((started, before)) = before {
            let delta = context.compute_stats().since(before);
            eprintln!(
                "{SCOPE} phase=init rows={rows} capacity_rows={capacity} static_uploads={} submissions={} elapsed_us={}",
                delta.static_uploads, delta.submissions, started.elapsed().as_micros()
            );
        }
    }
    let graph = cache.graph.as_ref().expect("vision graph was initialized");
    // A large request on a small device does not invalidate reusable weights.
    let rows = check_grid(grid, patches.len(), graph.capacity)?;
    let started = timing.then(std::time::Instant::now);
    let (output, batches, submissions) = match graph.forward(grid, patches) {
        Ok(result) => result,
        Err(err) => {
            cache.graph = None;
            return Err(err);
        }
    };
    if let Some(started) = started {
        policy.trace(SCOPE, UsedBackend::Vulkan, rows);
        eprintln!(
            "{SCOPE} phase=encode rows={rows} merged_rows={} batches={batches} submissions={submissions} diagnostic_submissions={} elapsed_us={}",
            grid.merged(), submissions - batches, started.elapsed().as_micros()
        );
    }
    Ok(output)
}

#[derive(Clone, Copy)]
struct Affine {
    weight: ArenaRegion,
    bias: ArenaRegion,
    eps: f32,
}

struct Constants(Vec<f32>);

impl Constants {
    fn push(&mut self, values: &[f32]) -> ArenaRegion {
        let mut offset = self.0.len() * size_of::<f32>();
        self.0.extend_from_slice(values);
        region(&mut offset, values.len())
    }

    fn affine(&mut self, norm: &super::Norm) -> Affine {
        let (weight, bias, eps) = norm.params();
        Affine {
            weight: self.push(weight),
            bias: self.push(bias),
            eps,
        }
    }
}

struct Projection {
    matrix: ResidentLinear,
    bias: ArenaRegion,
}

impl Projection {
    fn upload(
        ops: &mut Qwen3Ops<'static>,
        weights: &mut UploadedBuffers,
        constants: &mut Constants,
        linear: &Linear<'_>,
    ) -> Result<Self> {
        let binding = linear.weight_only_binding();
        Ok(Self {
            matrix: ResidentLinear::upload_tiled(ops, weights, binding.weight, binding.mode)?,
            bias: constants.push(
                linear
                    .bias()
                    .expect("PaddleOCR-VL vision projection has bias"),
            ),
        })
    }

    fn record(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        input: (ArenaRegion, usize),
        output: (ArenaRegion, usize),
        rows: usize,
    ) -> Result<()> {
        self.matrix.record(
            ops, commands, input.0, input.1, output.0, output.1, rows, None,
        )
    }
}

struct Layer {
    norm1: Affine,
    qkv: [Projection; 3],
    out: Projection,
    norm2: Affine,
    up: Projection,
    down: Projection,
}

#[repr(u32)]
#[derive(Clone, Copy)]
enum LayoutOp {
    AddBias,
    AddQkvBiases,
    AddResidual,
    GeluTanh,
    AddInterpolatedPosition,
    Merge,
}

#[allow(clippy::too_many_arguments)]
fn record_layout(
    ops: &Qwen3Ops<'_>,
    commands: &TokenCommands<'_>,
    kernel: usize,
    op: LayoutOp,
    source: ArenaRegion,
    target: ArenaRegion,
    extra: ArenaRegion,
    rows: usize,
    width: usize,
    grid: Option<Grid>,
) -> Result<()> {
    ops.record_custom(
        commands,
        kernel,
        None,
        &[
            op as u32,
            word(source),
            word(target),
            word(extra),
            width as u32,
            rows as u32,
            grid.map_or(0, |g| g.h as u32),
            grid.map_or(0, |g| g.w as u32),
            POSITION_SIDE as u32,
        ],
        [width.div_ceil(64) as u32, 1, rows as u32],
    )
}

pub(super) struct Graph {
    ops: Qwen3Ops<'static>,
    _weights: UploadedBuffers,
    capacity: usize,
    layout: usize,
    norm: usize,
    erf_gelu: usize,
    rope_bindings: OperatorBindings,
    hidden: ArenaRegion,
    normed: ArenaRegion,
    scratch: ArenaRegion,
    rope: ArenaRegion,
    positions: ArenaRegion,
    patch: Projection,
    layers: Vec<Layer>,
    post_norm: Affine,
    projector_norm: Affine,
    projector_up: Projection,
    projector_down: Projection,
}

impl Graph {
    fn new(vision: &Vision<'_>, context: &'static VulkanContext, capacity: usize) -> Result<Self> {
        let mut cursor = 0;
        let constants = region(&mut cursor, constants_len(vision));
        let hidden = region(&mut cursor, capacity * WIDTH);
        let normed = region(&mut cursor, capacity * WIDTH);
        // The FFN, Q/K/V, patch input and merged patches have disjoint lifetimes.
        let scratch = region(&mut cursor, capacity * MLP);
        let rope = region(&mut cursor, capacity * DIM);
        // Stage patches and RoPE together. The result and optional trace
        // checkpoints use the same host buffer after the input has been consumed.
        let staging = constants
            .size
            .max(capacity * (PATCH_VALUES + DIM) * size_of::<f32>())
            .max(hidden.size);
        let projections = vision.projections().count();
        let mut ops = Qwen3Ops::new_resident(context, cursor, projections + 2, staging)?;
        let layout = ops.add_shader(LAYOUT)?;
        let norm = ops.add_shader(NORM)?;
        let erf_gelu = ops.add_shader(ERF_GELU)?;
        let rope_bindings = ops.bind_buffers(&[])?;
        let mut weights = UploadedBuffers::new(context);
        let mut host = Constants(Vec::with_capacity(constants.size / size_of::<f32>()));
        let positions = host.push(&vision.positions);
        let patch = Projection::upload(&mut ops, &mut weights, &mut host, &vision.patch)?;
        let projector_up =
            Projection::upload(&mut ops, &mut weights, &mut host, &vision.projector_up)?;
        let projector_down =
            Projection::upload(&mut ops, &mut weights, &mut host, &vision.projector_down)?;
        let mut layers = Vec::with_capacity(vision.blocks.len());
        for Block {
            norm1,
            norm2,
            qkv: [q, k, v],
            out,
            up,
            down,
        } in &vision.blocks
        {
            let mut upload = |linear| Projection::upload(&mut ops, &mut weights, &mut host, linear);
            // Q/K/V bias vectors are adjacent in the same order as their outputs.
            let qkv = [upload(q)?, upload(k)?, upload(v)?];
            let out = upload(out)?;
            let up = upload(up)?;
            let down = upload(down)?;
            let norm1 = host.affine(norm1);
            let norm2 = host.affine(norm2);
            layers.push(Layer {
                norm1,
                qkv,
                out,
                norm2,
                up,
                down,
            });
        }
        let post_norm = host.affine(&vision.post_norm);
        let projector_norm = host.affine(&vision.projector_norm);
        debug_assert_eq!(host.0.len() * size_of::<f32>(), constants.size);
        ops.write_f32(constants, &host.0)?;
        Ok(Self {
            ops,
            _weights: weights,
            capacity,
            layout,
            norm,
            erf_gelu,
            rope_bindings,
            hidden,
            normed,
            scratch,
            rope,
            positions,
            patch,
            layers,
            post_norm,
            projector_norm,
            projector_up,
            projector_down,
        })
    }

    fn norm(
        &self,
        commands: &TokenCommands<'_>,
        source: ArenaRegion,
        target: ArenaRegion,
        affine: Affine,
        rows: usize,
    ) -> Result<()> {
        self.ops.record_custom(
            commands,
            self.norm,
            None,
            &[
                word(source),
                word(target),
                word(affine.weight),
                word(affine.bias),
                WIDTH as u32,
                affine.eps.to_bits(),
            ],
            [rows as u32, 1, 1],
        )
    }

    fn add_bias(
        &self,
        commands: &TokenCommands<'_>,
        target: ArenaRegion,
        bias: ArenaRegion,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        record_layout(
            &self.ops,
            commands,
            self.layout,
            LayoutOp::AddBias,
            target,
            target,
            bias,
            rows,
            width,
            None,
        )
    }

    fn layer(&self, commands: &TokenCommands<'_>, layer: &Layer, rows: usize) -> Result<()> {
        let hidden = (self.hidden, WIDTH);
        let normed = (self.normed, WIDTH);
        self.norm(commands, hidden.0, normed.0, layer.norm1, rows)?;
        let [q, k, v] =
            std::array::from_fn(|i| self.scratch.shifted(i * rows * WIDTH * size_of::<f32>()));
        for (projection, output) in layer.qkv.iter().zip([q, k, v]) {
            projection.record(&self.ops, commands, normed, (output, WIDTH), rows)?;
        }
        record_layout(
            &self.ops,
            commands,
            self.layout,
            LayoutOp::AddQkvBiases,
            q,
            q,
            layer.qkv[0].bias,
            rows * 3,
            WIDTH,
            None,
        )?;
        self.ops.record_qk_norm_rope_rows(
            commands,
            self.rope_bindings,
            q,
            k,
            HEADS,
            HEADS,
            DIM,
            self.rope,
            0.0,
            false,
            false,
            rows,
        )?;
        self.ops.record_online_attention(
            commands,
            q,
            k,
            v,
            normed.0,
            AttentionSpec {
                query_tokens: rows,
                key_tokens: rows,
                query_heads: HEADS,
                key_value_heads: HEADS,
                head_dim: DIM,
                causal: false,
                scale: (DIM as f32).sqrt().recip(),
            },
            0,
            0,
            HEADS * DIM,
            false,
            false,
        )?;
        layer
            .out
            .record(&self.ops, commands, normed, (q, WIDTH), rows)?;
        record_layout(
            &self.ops,
            commands,
            self.layout,
            LayoutOp::AddResidual,
            q,
            hidden.0,
            layer.out.bias,
            rows,
            WIDTH,
            None,
        )?;
        self.norm(commands, hidden.0, normed.0, layer.norm2, rows)?;
        let expanded = (self.scratch, MLP);
        layer
            .up
            .record(&self.ops, commands, normed, expanded, rows)?;
        record_layout(
            &self.ops,
            commands,
            self.layout,
            LayoutOp::GeluTanh,
            expanded.0,
            expanded.0,
            layer.up.bias,
            rows,
            MLP,
            None,
        )?;
        layer
            .down
            .record(&self.ops, commands, expanded, normed, rows)?;
        record_layout(
            &self.ops,
            commands,
            self.layout,
            LayoutOp::AddResidual,
            normed.0,
            hidden.0,
            layer.down.bias,
            rows,
            WIDTH,
            None,
        )
    }

    fn forward(&self, grid: Grid, patches: &[f32]) -> Result<(Vec<f32>, usize, usize)> {
        let rows = grid.patches();
        let merged = grid.merged();
        // Bound each submission by both model depth and the number of patch
        // rows. The largest grids use one block per submission.
        let blocks_per_batch = (2048 / rows).clamp(1, 3);
        let batches = self.layers.len().div_ceil(blocks_per_batch);
        let mut submissions = 0;
        let mut coefficients = Vec::with_capacity(rows * DIM);
        for (cos, sin) in vision_rope(grid) {
            coefficients.extend(cos);
            coefficients.extend(sin);
        }

        let commands = TokenCommands::begin(self.ops.context())?;
        self.ops
            .record_host_write_f32(&commands, self.scratch, 0, patches)?;
        self.ops.record_host_write_f32(
            &commands,
            self.rope,
            std::mem::size_of_val(patches),
            &coefficients,
        )?;
        self.patch.record(
            &self.ops,
            &commands,
            (self.scratch, PATCH_VALUES),
            (self.hidden, WIDTH),
            rows,
        )?;
        self.add_bias(&commands, self.hidden, self.patch.bias, rows, WIDTH)?;
        let commands = self.checkpoint(
            commands,
            "paddleocr_vl.patch_embed",
            None,
            rows,
            self.hidden,
            false,
            &mut submissions,
        )?;
        record_layout(
            &self.ops,
            &commands,
            self.layout,
            LayoutOp::AddInterpolatedPosition,
            self.hidden,
            self.hidden,
            self.positions,
            rows,
            WIDTH,
            Some(grid),
        )?;
        let mut commands = self.checkpoint(
            commands,
            "paddleocr_vl.vision_embed",
            None,
            rows,
            self.hidden,
            false,
            &mut submissions,
        )?;
        for (index, layer) in self.layers.iter().enumerate() {
            self.layer(&commands, layer, rows)?;
            let flush =
                (index + 1).is_multiple_of(blocks_per_batch) && index + 1 < self.layers.len();
            commands = self.checkpoint(
                commands,
                "paddleocr_vl.vision_block",
                Some(index),
                rows,
                self.hidden,
                flush,
                &mut submissions,
            )?;
        }

        self.norm(&commands, self.hidden, self.normed, self.post_norm, rows)?;
        let commands = self.checkpoint(
            commands,
            "paddleocr_vl.vision_norm",
            None,
            rows,
            self.normed,
            false,
            &mut submissions,
        )?;
        self.norm(
            &commands,
            self.normed,
            self.hidden,
            self.projector_norm,
            rows,
        )?;
        record_layout(
            &self.ops,
            &commands,
            self.layout,
            LayoutOp::Merge,
            self.hidden,
            self.scratch,
            self.positions,
            merged,
            MERGED_WIDTH,
            Some(grid),
        )?;
        let packed = (self.scratch, MERGED_WIDTH);
        let expanded = (self.normed, MERGED_WIDTH);
        self.projector_up
            .record(&self.ops, &commands, packed, expanded, merged)?;
        // The projector uses the erf GELU rather than the SigLIP tanh GELU.
        self.ops.record_custom(
            &commands,
            self.erf_gelu,
            None,
            &[
                word(expanded.0),
                word(self.projector_up.bias),
                MERGED_WIDTH as u32,
            ],
            [MERGED_WIDTH.div_ceil(64) as u32, 1, merged as u32],
        )?;
        self.projector_down.record(
            &self.ops,
            &commands,
            expanded,
            (self.hidden, HIDDEN),
            merged,
        )?;
        self.add_bias(
            &commands,
            self.hidden,
            self.projector_down.bias,
            merged,
            HIDDEN,
        )?;

        let mut output = vec![0.0; merged * HIDDEN];
        self.ops
            .submit_read_f32(commands, self.hidden, &mut output)?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err(VulkanError::UnsupportedShape(
                "non-finite vision projector output".into(),
            ));
        }
        trace("paddleocr_vl.projector", None, &[merged, HIDDEN], &output);
        Ok((output, batches, submissions + 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn checkpoint<'a>(
        &'a self,
        commands: TokenCommands<'a>,
        name: &str,
        layer: Option<usize>,
        rows: usize,
        region: ArenaRegion,
        flush: bool,
        submissions: &mut usize,
    ) -> Result<TokenCommands<'a>> {
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled(name) {
            let mut values = vec![0.0; rows * WIDTH];
            self.ops.submit_read_f32(commands, region, &mut values)?;
            *submissions += 1;
            trace(name, layer, &[rows, WIDTH], &values);
            return TokenCommands::begin(self.ops.context());
        }
        let _ = (name, layer, rows, region);
        if flush {
            *submissions += 1;
            commands.flush()
        } else {
            Ok(commands)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{add_positions, merge_patches};
    use super::*;

    #[test]
    fn arena_respects_storage_limits_and_largest_rectangular_grid() {
        let constants_bytes = 4 * 1024 * 1024;
        let minimum = constants_bytes + MIN_PATCH_ROWS * ROW_BYTES;
        assert!(layout_capacity(minimum - 1, constants_bytes).is_err());
        let rows = layout_capacity(minimum + 3 * ROW_BYTES, constants_bytes).unwrap();
        assert_eq!(rows, MIN_PATCH_ROWS);

        let rows = layout_capacity(u32::MAX as usize, constants_bytes).unwrap();
        assert_eq!(rows, MAX_PATCH_ROWS);
        let grid = Grid { h: 16, w: 512 };
        assert_eq!(
            check_grid(grid, MAX_PATCH_ROWS * PATCH_VALUES, rows).unwrap(),
            rows
        );
        assert!(check_grid(grid, MAX_PATCH_ROWS * PATCH_VALUES - 1, rows).is_err());
        assert!(check_grid(Grid { h: 1, w: 64 }, 64 * PATCH_VALUES, rows).is_err());
        assert!(check_grid(
            Grid {
                h: usize::MAX,
                w: 2
            },
            0,
            rows
        )
        .is_err());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn interpolated_positions_and_merge_match_rectangular_cpu_layout() {
        use crate::vulkan::leaked_test_context;

        // W > 27 clamps the edge of the position table, H < 27 shrinks it.
        let grid = Grid { h: 4, w: 34 };
        let rows = grid.patches();
        let mut size = 0;
        let hidden = region(&mut size, rows * WIDTH);
        let merged = region(&mut size, grid.merged() * MERGED_WIDTH);
        let positions = region(&mut size, POSITION_SIDE * POSITION_SIDE * WIDTH);
        let context = leaked_test_context();
        let mut ops = Qwen3Ops::new_with_size(context, size, 1).unwrap();
        let layout = ops.add_shader(LAYOUT).unwrap();
        let table: Vec<_> = (0..positions.size / 4)
            .map(|i| ((i % 71) as f32 - (i % 113) as f32) / 97.0)
            .collect();
        let input: Vec<_> = (0..rows * WIDTH).map(|i| (i % 257) as f32 / 37.0).collect();
        ops.write_f32(positions, &table).unwrap();
        ops.write_f32(hidden, &input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        record_layout(
            &ops,
            &commands,
            layout,
            LayoutOp::AddInterpolatedPosition,
            hidden,
            hidden,
            positions,
            rows,
            WIDTH,
            Some(grid),
        )
        .unwrap();
        record_layout(
            &ops,
            &commands,
            layout,
            LayoutOp::Merge,
            hidden,
            merged,
            positions,
            grid.merged(),
            MERGED_WIDTH,
            Some(grid),
        )
        .unwrap();
        let mut values = vec![0.0; input.len()];
        ops.submit_read_f32(commands, merged, &mut values).unwrap();

        let position_output = ops.read_f32(hidden, input.len()).unwrap();
        let mut expected = input;
        add_positions(&mut expected, &table, grid);
        for (num, (&actual, expected)) in position_output.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 3e-6,
                "index {num}: {actual} vs {expected}"
            );
        }
        assert_eq!(values, merge_patches(position_output, grid, WIDTH));
    }
}
