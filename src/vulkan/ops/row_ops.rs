use super::{as_u32, product, row_dispatch, ArenaRegion, Qwen3Ops, TokenCommands, VulkanError};

impl Qwen3Ops<'_> {
    pub(crate) fn record_bias_activation(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        values: ArenaRegion,
        bias: ArenaRegion,
        status: ArenaRegion,
        width: usize,
        rows: usize,
        relu: bool,
    ) -> Result<(), VulkanError> {
        let count = product("bias activation", &[rows, width])?;
        let push = [
            self.f32_word(values, count, "bias input")?,
            self.f32_word(bias, width, "bias")?,
            self.f32_word(status, 1, "bias status")?,
            as_u32(width, "bias width")?,
            u32::from(relu),
        ];
        self.record_custom(
            commands,
            pipeline,
            None,
            &push,
            row_dispatch(width.div_ceil(64), rows, &self.context.limits)?,
        )
    }

    pub(crate) fn record_layer_norm_rows(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        input: ArenaRegion,
        output: ArenaRegion,
        weights: ArenaRegion,
        bias: ArenaRegion,
        width: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), VulkanError> {
        if width == 0 || rows == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(VulkanError::UnsupportedShape(
                "invalid LayerNorm geometry or epsilon".into(),
            ));
        }
        let count = product("LayerNorm rows", &[rows, width])?;
        let push = [
            self.f32_word(input, count, "LayerNorm input")?,
            self.f32_word(output, count, "LayerNorm output")?,
            self.f32_word(weights, width, "LayerNorm weights")?,
            self.f32_word(bias, width, "LayerNorm bias")?,
            as_u32(width, "LayerNorm width")?,
            as_u32(rows, "LayerNorm rows")?,
            eps.to_bits(),
        ];
        let (x, y) = crate::vulkan::dispatch_grid(rows, &self.context.limits)?;
        self.record_custom(commands, pipeline, None, &push, [x, y, 1])
    }

    pub(crate) fn record_fsmn_shift(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        input: ArenaRegion,
        output: ArenaRegion,
        weights: ArenaRegion,
        width: usize,
        rows: usize,
        kernel: usize,
    ) -> Result<(), VulkanError> {
        if kernel == 0 || kernel % 2 == 0 || rows > i32::MAX as usize || kernel > i32::MAX as usize
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid centered FSMN geometry".into(),
            ));
        }
        let count = product("FSMN rows", &[rows, width])?;
        let coefficients = product("FSMN weights", &[kernel, width])?;
        let push = [
            self.f32_word(input, count, "FSMN input")?,
            self.f32_word(output, count, "FSMN output")?,
            self.f32_word(weights, coefficients, "FSMN weights")?,
            as_u32(width, "FSMN width")?,
            as_u32(rows, "FSMN rows")?,
            as_u32(kernel, "FSMN kernel")?,
        ];
        self.record_custom(
            commands,
            pipeline,
            None,
            &push,
            row_dispatch(width.div_ceil(64), rows, &self.context.limits)?,
        )
    }

    pub(crate) fn record_split_qkv_rows(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        input: ArenaRegion,
        [q, k, v]: [ArenaRegion; 3],
        width: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let count = product("QKV plane", &[rows, width])?;
        let push = [
            self.f32_word(input, product("QKV rows", &[count, 3])?, "QKV input")?,
            self.f32_word(q, count, "QKV Q")?,
            self.f32_word(k, count, "QKV K")?,
            self.f32_word(v, count, "QKV V")?,
            as_u32(width, "QKV width")?,
        ];
        self.record_custom(
            commands,
            pipeline,
            None,
            &push,
            row_dispatch(width.div_ceil(64), rows, &self.context.limits)?,
        )
    }
}
