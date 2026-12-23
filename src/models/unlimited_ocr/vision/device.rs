mod attention;

use super::{Block, Conv, Norm, Vision, HIDDEN};
use crate::ops::nn::Linear;
use crate::vulkan::dense::{ResidentLinear, UploadedBuffers};
use crate::vulkan::ops::{ArenaRegion, Qwen3Ops, TokenCommands};
use crate::vulkan::{VulkanContext, VulkanError};
use attention::Attention;

type Result<T> = std::result::Result<T, VulkanError>;

const PIXEL_SIDE: usize = 2048;
const SAM_SIDE: usize = PIXEL_SIDE / 16;
const SAM_ROWS: usize = SAM_SIDE * SAM_SIDE;
const SAM_WIDTH: usize = 768;
const CLIP_SIDE: usize = SAM_SIDE / 4;
const CLIP_ROWS: usize = CLIP_SIDE * CLIP_SIDE + 1;
const CLIP_WIDTH: usize = 1024;
const VISUAL_ROWS: usize = CLIP_SIDE * (CLIP_SIDE + 1) + 1;
const PIXELS: usize = PIXEL_SIDE * PIXEL_SIDE * 3;

const IM2COL: u32 = 0;
const PACK_WINDOWS: u32 = 1;
const ADD_WINDOWS: u32 = 2;
const ADD_RESIDUAL: u32 = 3;
const ADD_BIAS: u32 = 4;
const QUICK_GELU: u32 = 5;
const ADD_POSITION: u32 = 6;
const CLIP_EMBED: u32 = 7;
const JOIN_FEATURES: u32 = 8;
const PACK_VISUAL: u32 = 9;

/// Upload one host-side projection to the device. The shared Vulkan layer
/// takes the weight and the mode rather than the model-facing `Linear`,
/// so the dependency runs from the model towards the shared layer.
fn resident_tiled(
    ops: &mut Qwen3Ops<'static>,
    weights: &mut UploadedBuffers,
    linear: &Linear<'_>,
) -> Result<ResidentLinear> {
    let binding = linear.binding();
    ResidentLinear::upload_tiled(ops, weights, binding.weight, binding.mode)
}

fn word(region: ArenaRegion) -> u32 {
    (region.offset / 4) as u32
}

fn reserve(cursor: &mut usize, floats: usize) -> ArenaRegion {
    let region = ArenaRegion {
        offset: *cursor,
        size: floats * 4,
    };
    *cursor = region.end();
    region
}

struct Constants {
    cursor: usize,
    values: Vec<f32>,
}

impl Constants {
    fn push(&mut self, data: &[f32]) -> ArenaRegion {
        self.values.extend_from_slice(data);
        reserve(&mut self.cursor, data.len())
    }
}

#[derive(Clone, Copy)]
struct Affine {
    weights: ArenaRegion,
    bias: ArenaRegion,
    eps: f32,
}

impl Affine {
    fn new(constants: &mut Constants, norm: &Norm) -> Self {
        Self {
            weights: constants.push(&norm.weight),
            bias: constants.push(&norm.bias),
            eps: norm.eps,
        }
    }
}

struct LayerParams {
    norm1: Affine,
    norm2: Affine,
    qkv_bias: ArenaRegion,
    projection_bias: ArenaRegion,
    up_bias: ArenaRegion,
    down_bias: ArenaRegion,
    relative: Option<(ArenaRegion, ArenaRegion)>,
}

impl LayerParams {
    fn new(constants: &mut Constants, block: &Block<'_>) -> Self {
        Self {
            norm1: Affine::new(constants, &block.n1),
            norm2: Affine::new(constants, &block.n2),
            qkv_bias: constants.push(block.qkv.bias().expect("vision QKV bias")),
            projection_bias: constants.push(block.proj.bias().expect("vision projection bias")),
            up_bias: constants.push(block.up.bias().expect("vision FFN up bias")),
            down_bias: constants.push(block.down.bias().expect("vision FFN down bias")),
            relative: (block.window != 0)
                .then(|| (constants.push(&block.rel_h), constants.push(&block.rel_w))),
        }
    }
}

struct Layer {
    params: LayerParams,
    window: usize,
    qkv: ResidentLinear,
    projection: ResidentLinear,
    up: ResidentLinear,
    down: ResidentLinear,
}

impl Layer {
    fn upload(
        ops: &mut Qwen3Ops<'static>,
        weights: &mut UploadedBuffers,
        layer: &Block<'_>,
        params: LayerParams,
    ) -> Result<Self> {
        Ok(Self {
            params,
            window: layer.window,
            qkv: resident_tiled(ops, weights, &layer.qkv)?,
            projection: resident_tiled(ops, weights, &layer.proj)?,
            up: resident_tiled(ops, weights, &layer.up)?,
            down: resident_tiled(ops, weights, &layer.down)?,
        })
    }
}

struct Convolution {
    linear: ResidentLinear,
    channels: usize,
    output_channels: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
}

impl Convolution {
    fn upload(
        ops: &mut Qwen3Ops<'static>,
        weights: &mut UploadedBuffers,
        conv: &Conv<'_>,
    ) -> Result<Self> {
        Ok(Self {
            linear: resident_tiled(ops, weights, &conv.linear)?,
            channels: conv.cin,
            output_channels: conv.linear.n_out(),
            kernel: conv.k,
            stride: conv.stride,
            pad: conv.pad,
        })
    }
}

#[derive(Default)]
struct LayoutPush {
    op: u32,
    source: u32,
    target: u32,
    extra: u32,
    bias: u32,
    width: u32,
    count: u32,
    side: u32,
    kernel: u32,
    stride: u32,
    pad: u32,
}

impl LayoutPush {
    fn new(op: u32, source: ArenaRegion, target: ArenaRegion, rows: usize, width: usize) -> Self {
        Self {
            op,
            source: word(source),
            target: word(target),
            width: width as u32,
            count: (rows * width) as u32,
            ..Self::default()
        }
    }

    fn words(&self) -> [u32; 11] {
        [
            self.op,
            self.source,
            self.target,
            self.extra,
            self.bias,
            self.width,
            self.count,
            self.side,
            self.kernel,
            self.stride,
            self.pad,
        ]
    }
}

fn record_layout(
    ops: &Qwen3Ops<'_>,
    commands: &TokenCommands<'_>,
    shader: usize,
    push: LayoutPush,
) -> Result<()> {
    let groups = push.count.div_ceil(64);
    let x = groups.min(65_535);
    ops.record_custom(
        commands,
        shader,
        None,
        &push.words(),
        [x, groups.div_ceil(x), 1],
    )
}

pub(in crate::models) struct DeviceVision {
    ops: Qwen3Ops<'static>,
    _weights: UploadedBuffers,
    layout: usize,
    norm: usize,
    gelu: usize,
    attention: Attention,
    hidden: ArenaRegion,
    normed: ArenaRegion,
    branch: ArenaRegion,
    qkv: ArenaRegion,
    expanded: ArenaRegion,
    sam_output: ArenaRegion,
    visual: ArenaRegion,
    patch: Convolution,
    patch_bias: ArenaRegion,
    sam_pos: ArenaRegion,
    sam: Vec<Layer>,
    neck0: Convolution,
    neck1: Affine,
    neck2: Convolution,
    neck3: Affine,
    net2: Convolution,
    net3: Convolution,
    cls: ArenaRegion,
    clip_pos: ArenaRegion,
    pre: Affine,
    clip: Vec<Layer>,
    projector: ResidentLinear,
    projector_bias: ArenaRegion,
    newline: ArenaRegion,
    separator: ArenaRegion,
}

impl DeviceVision {
    pub(in crate::models) fn new(
        vision: &Vision<'_>,
        context: &'static VulkanContext,
    ) -> Result<Self> {
        if vision.pixel_side != PIXEL_SIDE {
            return Err(VulkanError::UnsupportedShape(
                "Vulkan Unlimited-SVG expects a 2048px global view".into(),
            ));
        }
        let padded_rows = vision
            .sam
            .iter()
            .map(|layer| (SAM_SIDE.div_ceil(layer.window) * layer.window).pow(2))
            .max()
            .expect("SAM layers");
        let mut cursor = 0;
        let hidden = reserve(&mut cursor, SAM_ROWS * SAM_WIDTH);
        let normed = reserve(&mut cursor, padded_rows * SAM_WIDTH);
        let branch = reserve(&mut cursor, (padded_rows * SAM_WIDTH).max(PIXELS));
        let qkv = reserve(&mut cursor, padded_rows * 3 * SAM_WIDTH);
        // The global relative score tables and the SAM FFN activation peak at 192 MiB each.
        let expanded = reserve(&mut cursor, SAM_ROWS * 3072);
        let sam_output = reserve(&mut cursor, (CLIP_ROWS - 1) * CLIP_WIDTH);
        let visual = reserve(&mut cursor, VISUAL_ROWS * HIDDEN);
        let mut constants = Constants {
            cursor,
            values: Vec::new(),
        };
        let patch_bias = constants.push(vision.patch.linear.bias().expect("SAM patch bias"));
        let sam_pos = constants.push(&vision.sam_pos);
        let sam_params: Vec<_> = vision
            .sam
            .iter()
            .map(|layer| LayerParams::new(&mut constants, layer))
            .collect();
        let neck1 = Affine::new(&mut constants, &vision.neck1);
        let neck3 = Affine::new(&mut constants, &vision.neck3);
        let cls = constants.push(&vision.cls);
        let clip_pos = constants.push(&vision.clip_pos);
        let pre = Affine::new(&mut constants, &vision.pre);
        let clip_params: Vec<_> = vision
            .clip
            .iter()
            .map(|layer| LayerParams::new(&mut constants, layer))
            .collect();
        let projector_bias =
            constants.push(vision.projector.bias().expect("visual projector bias"));
        let newline = constants.push(&vision.newline);
        let separator = constants.push(&vision.separator);
        let mut ops = Qwen3Ops::new_device_local_with_size(
            context,
            constants.cursor,
            4 * (vision.sam.len() + vision.clip.len()) + 7,
        )?;
        let layout = ops.add_shader(include_bytes!(
            "../../../../shaders/bin/usvg_vision_layout.spv"
        ))?;
        let norm = ops.add_shader(include_bytes!(
            "../../../../shaders/bin/usvg_vision_norm.spv"
        ))?;
        let gelu = ops.add_shader(include_bytes!("../../../../shaders/bin/bias_gelu.spv"))?;
        let attention = Attention::new(&mut ops)?;
        ops.write_f32(
            ArenaRegion {
                offset: cursor,
                size: constants.cursor - cursor,
            },
            &constants.values,
        )?;
        drop(constants);

        let mut weights = UploadedBuffers::new(context);
        let patch = Convolution::upload(&mut ops, &mut weights, &vision.patch)?;
        let sam = vision
            .sam
            .iter()
            .zip(sam_params)
            .map(|(layer, params)| Layer::upload(&mut ops, &mut weights, layer, params))
            .collect::<Result<_>>()?;
        let neck0 = Convolution::upload(&mut ops, &mut weights, &vision.neck0)?;
        let neck2 = Convolution::upload(&mut ops, &mut weights, &vision.neck2)?;
        let net2 = Convolution::upload(&mut ops, &mut weights, &vision.net2)?;
        let net3 = Convolution::upload(&mut ops, &mut weights, &vision.net3)?;
        let clip = vision
            .clip
            .iter()
            .zip(clip_params)
            .map(|(layer, params)| Layer::upload(&mut ops, &mut weights, layer, params))
            .collect::<Result<_>>()?;
        let projector = resident_tiled(&mut ops, &mut weights, &vision.projector)?;
        Ok(Self {
            ops,
            _weights: weights,
            layout,
            norm,
            gelu,
            attention,
            hidden,
            normed,
            branch,
            qkv,
            expanded,
            sam_output,
            visual,
            patch,
            patch_bias,
            sam_pos,
            sam,
            neck0,
            neck1,
            neck2,
            neck3,
            net2,
            net3,
            cls,
            clip_pos,
            pre,
            clip,
            projector,
            projector_bias,
            newline,
            separator,
        })
    }

    fn map(&self, commands: &TokenCommands<'_>, push: LayoutPush) -> Result<()> {
        record_layout(&self.ops, commands, self.layout, push)
    }

    fn layer_norm(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        output: ArenaRegion,
        affine: Affine,
        rows: usize,
    ) -> Result<()> {
        self.ops.record_custom(
            commands,
            self.norm,
            None,
            &[
                word(input),
                word(output),
                word(affine.weights),
                word(affine.bias),
                (affine.weights.size / 4) as u32,
                affine.eps.to_bits(),
            ],
            [rows as u32, 1, 1],
        )
    }

    fn conv(
        &self,
        commands: &TokenCommands<'_>,
        conv: &Convolution,
        input: ArenaRegion,
        output: ArenaRegion,
        side: usize,
    ) -> Result<usize> {
        let out_side = (side + 2 * conv.pad - conv.kernel) / conv.stride + 1;
        let rows = out_side * out_side;
        let width = conv.channels * conv.kernel * conv.kernel;
        let input = if conv.kernel == 1 && conv.stride == 1 && conv.pad == 0 {
            input
        } else {
            self.map(
                commands,
                LayoutPush {
                    side: side as u32,
                    kernel: conv.kernel as u32,
                    stride: conv.stride as u32,
                    pad: conv.pad as u32,
                    ..LayoutPush::new(IM2COL, input, self.expanded, rows, width)
                },
            )?;
            self.expanded
        };
        conv.linear.record(
            &self.ops,
            commands,
            input,
            width,
            output,
            conv.output_channels,
            rows,
            None,
        )?;
        Ok(out_side)
    }

    fn layer(&self, commands: &TokenCommands<'_>, block: &Layer, sam: bool) -> Result<()> {
        let (rows, width) = if sam {
            (SAM_ROWS, SAM_WIDTH)
        } else {
            (CLIP_ROWS, CLIP_WIDTH)
        };
        let windowed = sam && block.window < SAM_SIDE;
        let batches = if windowed {
            SAM_SIDE.div_ceil(block.window).pow(2)
        } else {
            1
        };
        let tokens = if windowed {
            block.window * block.window
        } else {
            rows
        };
        let attention_rows = batches * tokens;
        self.layer_norm(commands, self.hidden, self.normed, block.params.norm1, rows)?;
        if windowed {
            self.map(
                commands,
                LayoutPush {
                    side: SAM_SIDE as u32,
                    kernel: block.window as u32,
                    ..LayoutPush::new(
                        PACK_WINDOWS,
                        self.normed,
                        self.branch,
                        attention_rows,
                        width,
                    )
                },
            )?;
        }
        let attention_input = if windowed { self.branch } else { self.normed };
        block.qkv.record(
            &self.ops,
            commands,
            attention_input,
            width,
            self.qkv,
            3 * width,
            attention_rows,
            None,
        )?;
        self.map(
            commands,
            LayoutPush {
                bias: word(block.params.qkv_bias),
                ..LayoutPush::new(ADD_BIAS, self.qkv, self.qkv, attention_rows, 3 * width)
            },
        )?;
        self.attention.record(
            &self.ops,
            commands,
            self.qkv,
            self.normed,
            self.expanded,
            block.params.relative,
            batches,
            tokens,
            width / 64,
            block.window,
        )?;
        block.projection.record(
            &self.ops,
            commands,
            self.normed,
            width,
            self.branch,
            width,
            attention_rows,
            None,
        )?;
        self.map(
            commands,
            LayoutPush {
                bias: word(block.params.projection_bias),
                side: SAM_SIDE as u32,
                kernel: block.window as u32,
                ..LayoutPush::new(
                    if windowed { ADD_WINDOWS } else { ADD_RESIDUAL },
                    self.branch,
                    self.hidden,
                    attention_rows,
                    width,
                )
            },
        )?;
        self.layer_norm(commands, self.hidden, self.normed, block.params.norm2, rows)?;
        let expanded_width = width * 4;
        block.up.record(
            &self.ops,
            commands,
            self.normed,
            width,
            self.expanded,
            expanded_width,
            rows,
            None,
        )?;
        if sam {
            self.ops.record_custom(
                commands,
                self.gelu,
                None,
                &[
                    word(self.expanded),
                    word(block.params.up_bias),
                    expanded_width as u32,
                ],
                [expanded_width.div_ceil(64) as u32, 1, rows as u32],
            )?;
        } else {
            self.map(
                commands,
                LayoutPush {
                    bias: word(block.params.up_bias),
                    ..LayoutPush::new(
                        QUICK_GELU,
                        self.expanded,
                        self.expanded,
                        rows,
                        expanded_width,
                    )
                },
            )?;
        }
        block.down.record(
            &self.ops,
            commands,
            self.expanded,
            expanded_width,
            self.branch,
            width,
            rows,
            None,
        )?;
        self.map(
            commands,
            LayoutPush {
                bias: word(block.params.down_bias),
                ..LayoutPush::new(ADD_RESIDUAL, self.branch, self.hidden, rows, width)
            },
        )
    }

    pub(in crate::models) fn encode(
        &self,
        pixels: &[f32],
    ) -> Result<(&Qwen3Ops<'static>, ArenaRegion)> {
        if pixels.len() != PIXELS {
            return Err(VulkanError::UnsupportedShape(
                "invalid Unlimited-SVG image dimensions".into(),
            ));
        }
        self.ops.write_f32(self.branch, pixels)?;
        let mut commands = TokenCommands::begin(self.ops.context())?;
        let side = self.conv(&commands, &self.patch, self.branch, self.hidden, PIXEL_SIDE)?;
        if side != SAM_SIDE {
            return Err(VulkanError::UnsupportedShape(format!(
                "DeepEncoder patch grid side {side} does not match {SAM_SIDE}"
            )));
        }
        self.map(
            &commands,
            LayoutPush {
                extra: word(self.sam_pos),
                bias: word(self.patch_bias),
                ..LayoutPush::new(ADD_POSITION, self.hidden, self.hidden, SAM_ROWS, SAM_WIDTH)
            },
        )?;
        let sam_shape = [SAM_SIDE, SAM_SIDE, SAM_WIDTH];
        commands = self.checkpoint(
            commands,
            "usvg.sam_embed",
            None,
            &sam_shape,
            self.hidden,
            false,
        )?;
        for (index, block) in self.sam.iter().enumerate() {
            self.layer(&commands, block, true)?;
            commands = self.checkpoint(
                commands,
                "usvg.sam_layer",
                Some(index),
                &sam_shape,
                self.hidden,
                true,
            )?;
        }

        self.conv(&commands, &self.neck0, self.hidden, self.branch, SAM_SIDE)?;
        self.layer_norm(&commands, self.branch, self.branch, self.neck1, SAM_ROWS)?;
        self.conv(&commands, &self.neck2, self.branch, self.hidden, SAM_SIDE)?;
        self.layer_norm(&commands, self.hidden, self.hidden, self.neck3, SAM_ROWS)?;
        let side = self.conv(&commands, &self.net2, self.hidden, self.branch, SAM_SIDE)?;
        let side = self.conv(&commands, &self.net3, self.branch, self.sam_output, side)?;
        if side != CLIP_SIDE {
            return Err(VulkanError::UnsupportedShape(format!(
                "DeepEncoder CLIP grid side {side} does not match {CLIP_SIDE}"
            )));
        }
        commands = self.checkpoint(
            commands,
            "usvg.sam",
            None,
            &[side, side, CLIP_WIDTH],
            self.sam_output,
            true,
        )?;
        let clip_shape = [CLIP_ROWS, CLIP_WIDTH];
        self.map(
            &commands,
            LayoutPush {
                extra: word(self.cls),
                bias: word(self.clip_pos),
                ..LayoutPush::new(
                    CLIP_EMBED,
                    self.sam_output,
                    self.hidden,
                    CLIP_ROWS,
                    CLIP_WIDTH,
                )
            },
        )?;
        self.layer_norm(&commands, self.hidden, self.hidden, self.pre, CLIP_ROWS)?;
        commands = self.checkpoint(
            commands,
            "usvg.clip_embed",
            None,
            &clip_shape,
            self.hidden,
            false,
        )?;
        for (index, block) in self.clip.iter().enumerate() {
            self.layer(&commands, block, false)?;
            commands = self.checkpoint(
                commands,
                "usvg.clip_layer",
                Some(index),
                &clip_shape,
                self.hidden,
                (index + 1) % 4 == 0,
            )?;
        }

        self.map(
            &commands,
            LayoutPush {
                extra: word(self.sam_output),
                ..LayoutPush::new(
                    JOIN_FEATURES,
                    self.hidden,
                    self.normed,
                    CLIP_ROWS - 1,
                    2 * CLIP_WIDTH,
                )
            },
        )?;
        self.projector.record(
            &self.ops,
            &commands,
            self.normed,
            2 * CLIP_WIDTH,
            self.branch,
            HIDDEN,
            CLIP_ROWS - 1,
            None,
        )?;
        self.map(
            &commands,
            LayoutPush {
                bias: word(self.projector_bias),
                ..LayoutPush::new(ADD_BIAS, self.branch, self.branch, CLIP_ROWS - 1, HIDDEN)
            },
        )?;
        self.map(
            &commands,
            LayoutPush {
                extra: word(self.newline),
                bias: word(self.separator),
                side: CLIP_SIDE as u32,
                ..LayoutPush::new(PACK_VISUAL, self.branch, self.visual, VISUAL_ROWS, HIDDEN)
            },
        )?;
        commands.submit_and_wait()?;
        self.trace("usvg.visual", None, &[VISUAL_ROWS, HIDDEN], self.visual)?;
        Ok((&self.ops, self.visual))
    }

    fn checkpoint<'a>(
        &'a self,
        mut commands: TokenCommands<'a>,
        name: &str,
        layer: Option<usize>,
        shape: &[usize],
        region: ArenaRegion,
        flush: bool,
    ) -> Result<TokenCommands<'a>> {
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled(name) {
            // The host reads what this submission writes.
            commands.host_reads_arena();
            commands.submit_and_wait()?;
            self.trace(name, layer, shape, region)?;
            return TokenCommands::begin(self.ops.context());
        }
        let _ = (name, layer, shape, region);
        if flush {
            commands.flush()
        } else {
            Ok(commands)
        }
    }

    fn trace(
        &self,
        name: &str,
        layer: Option<usize>,
        shape: &[usize],
        region: ArenaRegion,
    ) -> Result<()> {
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled(name) {
            let mut values = vec![0.0; shape.iter().product()];
            self.ops.read_f32_into(region, &mut values)?;
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                name, layer, shape, &values,
            ));
        }
        let _ = (name, layer, shape, region);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn vision_layout_preserves_padding_channel_order_and_visual_tokens() {
        let context = crate::ops::float::shared_vulkan_context().unwrap();
        let mut cursor = 0;
        let image = reserve(&mut cursor, 18);
        let columns = reserve(&mut cursor, 32);
        let windowed = reserve(&mut cursor, 32);
        let bias = reserve(&mut cursor, 2);
        let projected = reserve(&mut cursor, 4);
        let newline = reserve(&mut cursor, 1);
        let separator = reserve(&mut cursor, 1);
        let visual = reserve(&mut cursor, 7);
        let mut ops = Qwen3Ops::new_with_size(context, cursor, 1).unwrap();
        let shader = ops
            .add_shader(include_bytes!(
                "../../../../shaders/bin/usvg_vision_layout.spv"
            ))
            .unwrap();
        let pixels: Vec<_> = (1..=9).flat_map(|v| [v as f32, (10 * v) as f32]).collect();
        ops.write_f32(image, &pixels).unwrap();
        ops.write_f32(bias, &[0.25, 0.5]).unwrap();
        ops.write_f32(projected, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        ops.write_f32(newline, &[100.0]).unwrap();
        ops.write_f32(separator, &[200.0]).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        for push in [
            LayoutPush {
                side: 3,
                kernel: 2,
                stride: 2,
                pad: 1,
                ..LayoutPush::new(IM2COL, image, columns, 4, 8)
            },
            LayoutPush {
                side: 3,
                kernel: 2,
                ..LayoutPush::new(PACK_WINDOWS, image, windowed, 16, 2)
            },
            LayoutPush {
                side: 3,
                kernel: 2,
                bias: word(bias),
                ..LayoutPush::new(ADD_WINDOWS, windowed, image, 16, 2)
            },
            LayoutPush {
                side: 2,
                extra: word(newline),
                bias: word(separator),
                ..LayoutPush::new(PACK_VISUAL, projected, visual, 7, 1)
            },
        ] {
            record_layout(&ops, &commands, shader, push).unwrap();
        }
        commands.submit_and_wait().unwrap();
        assert_eq!(
            ops.read_f32(columns, 32).unwrap(),
            &[
                0., 0., 0., 1., 0., 0., 0., 10., 0., 0., 2., 3., 0., 0., 20., 30., 0., 4., 0., 7.,
                0., 40., 0., 70., 5., 6., 8., 9., 50., 60., 80., 90.
            ]
        );
        let windowed = ops.read_f32(windowed, 32).unwrap();
        assert_eq!(&windowed[8..16], &[3., 30., 0., 0., 6., 60., 0., 0.]);
        assert_eq!(&windowed[24..], &[9., 90., 0., 0., 0., 0., 0., 0.]);
        for (index, &value) in ops.read_f32(image, 18).unwrap().iter().enumerate() {
            assert_eq!(value, 2.0 * pixels[index] + [0.25, 0.5][index % 2]);
        }
        assert_eq!(
            ops.read_f32(visual, 7).unwrap(),
            &[1., 2., 100., 3., 4., 100., 200.]
        );
    }
}
