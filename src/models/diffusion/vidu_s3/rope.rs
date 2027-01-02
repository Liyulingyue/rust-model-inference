//! CPU/GPU-neutral rotary tables for the Vidu-S3 DiT.

#[derive(Clone, Debug)]
pub(crate) struct Rotary {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub tokens: usize,
    pub widths: Vec<usize>,
}

impl Rotary {
    /// Video RoPE with axes `(time, y, x)` in raster order.
    pub(crate) fn video(
        grids: &[(usize, usize, usize)],
        start: usize,
        head_dim: usize,
        pinned: bool,
    ) -> Result<Self, String> {
        if head_dim == 0 || !head_dim.is_multiple_of(16) {
            return Err("Vidu video RoPE needs a positive head dimension divisible by 16".into());
        }
        let widths = vec![head_dim / 4, 3 * head_dim / 8, 3 * head_dim / 8];
        let half = head_dim / 2;
        let tokens = grids
            .iter()
            .try_fold(0usize, |total, &(frames, height, width)| {
                frames
                    .checked_mul(height)
                    .and_then(|value| value.checked_mul(width))
                    .and_then(|value| total.checked_add(value))
                    .ok_or_else(|| "Vidu video RoPE token count overflow".to_string())
            })?;
        let mut cos = vec![0.0f32; tokens * half];
        let mut sin = vec![0.0f32; tokens * half];
        let mut token = 0usize;
        let mut frame_start = start;
        for &(frames, height, width) in grids {
            for frame in 0..frames {
                let time = if pinned { 0 } else { frame_start + frame };
                for y in 0..height {
                    for x in 0..width {
                        let positions = [time as f32, y as f32, x as f32];
                        let mut axis_offset = 0usize;
                        for (axis, &axis_width) in widths.iter().enumerate() {
                            let table = token * half + axis_offset / 2;
                            fill_axis(
                                &mut cos[table..table + axis_width / 2],
                                &mut sin[table..table + axis_width / 2],
                                positions[axis],
                                axis_width,
                            );
                            axis_offset += axis_width;
                        }
                        token += 1;
                    }
                }
            }
            frame_start += frames;
        }
        Ok(Self {
            cos,
            sin,
            tokens,
            widths,
        })
    }

    /// One-axis temporal RoPE used by audio tokens and the context segment.
    pub(crate) fn temporal(
        start: usize,
        length: usize,
        dim: usize,
        interpolation: f32,
    ) -> Result<Self, String> {
        if dim == 0 || !dim.is_multiple_of(2) || !interpolation.is_finite() || interpolation <= 0.0
        {
            return Err("Vidu temporal RoPE needs a positive even dim and interpolation".into());
        }
        let half = dim / 2;
        let mut cos = vec![0.0f32; length * half];
        let mut sin = vec![0.0f32; length * half];
        let inverse_time = 1.0 / interpolation;
        for token in 0..length {
            let position = (token + start) as f32 * inverse_time;
            fill_axis(
                &mut cos[token * half..(token + 1) * half],
                &mut sin[token * half..(token + 1) * half],
                position,
                dim,
            );
        }
        Ok(Self {
            cos,
            sin,
            tokens: length,
            widths: vec![dim],
        })
    }

    pub(crate) fn table_width(&self) -> usize {
        self.widths.iter().sum()
    }
}

fn fill_axis(cos: &mut [f32], sin: &mut [f32], position: f32, width: usize) {
    for (index, (cosine, sine)) in cos.iter_mut().zip(sin.iter_mut()).enumerate() {
        let frequency = (-16.0 * index as f32 / width as f32).exp2();
        let (s, c) = (position * frequency).sin_cos();
        *cosine = c;
        *sine = s;
    }
}

/// Rotate a `[tokens, heads, head_dim]` tensor in place.
pub(crate) fn apply_rotary(
    values: &mut [f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rope: &Rotary,
) -> Result<(), String> {
    let rotary_width = rope.table_width();
    let half = rotary_width / 2;
    if head_dim < rotary_width
        || rope.cos.len() != rope.tokens.saturating_mul(half)
        || rope.sin.len() != rope.cos.len()
        || values.len() != tokens.saturating_mul(heads).saturating_mul(head_dim)
        || (rope.tokens != 1 && rope.tokens != tokens)
    {
        return Err("invalid Vidu RoPE shape".into());
    }
    let mut axes = Vec::with_capacity(rope.widths.len());
    let mut offset = 0usize;
    for &width in &rope.widths {
        axes.push((offset, width));
        offset += width;
    }
    for token in 0..tokens {
        let table_token = if rope.tokens == 1 { 0 } else { token };
        let table_base = table_token * half;
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            for &(axis_start, width) in &axes {
                let pair_count = width / 2;
                let axis_base = table_base + axis_start / 2;
                for pair in 0..pair_count {
                    let left = base + axis_start + pair;
                    let right = left + pair_count;
                    let a = values[left];
                    let b = values[right];
                    let cosine = rope.cos[axis_base + pair];
                    let sine = rope.sin[axis_base + pair];
                    values[left] = a * cosine - b * sine;
                    values[right] = b * cosine + a * sine;
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn add_identity_all(
    values: &mut [f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    identity: &[f32],
) -> Result<(), String> {
    if identity.len() != head_dim
        || values.len() != tokens.saturating_mul(heads).saturating_mul(head_dim)
    {
        return Err("invalid Vidu identity embedding shape".into());
    }
    for token in 0..tokens {
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            for index in 0..head_dim {
                values[base + index] += identity[index];
            }
        }
    }
    Ok(())
}

pub(crate) fn add_identity_per_token(
    values: &mut [f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    identities: &[f32],
) -> Result<(), String> {
    if identities.len() != tokens.saturating_mul(head_dim)
        || values.len() != tokens.saturating_mul(heads).saturating_mul(head_dim)
    {
        return Err("invalid Vidu reference identity shape".into());
    }
    for token in 0..tokens {
        let identity = &identities[token * head_dim..(token + 1) * head_dim];
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            for index in 0..head_dim {
                values[base + index] += identity[index];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_rope_has_three_axes_and_preserves_tail() {
        let rope = Rotary::video(&[(1, 2, 1)], 0, 128, false).unwrap();
        assert_eq!(rope.widths, [32, 48, 48]);
        let mut values = vec![0.0f32; 2 * 32 * 128];
        let base = 32 * 128;
        values[base + 32] = 1.0;
        values[base + 56] = 2.0;
        apply_rotary(&mut values, 2, 32, 128, &rope).unwrap();
        let (sine, cosine) = 1f32.sin_cos();
        assert!((values[base + 32] - (cosine - 2.0 * sine)).abs() < 1e-6);
        assert!((values[base + 56] - (sine + 2.0 * cosine)).abs() < 1e-6);
        assert_eq!(values[127], 0.0);
    }

    #[test]
    fn temporal_broadcast_and_positions_follow_the_official_formula() {
        let rope = Rotary::temporal(8, 25, 32, 8.333333333333334).unwrap();
        assert_eq!(rope.cos.len(), 25 * 16);
        let one = Rotary::temporal(1, 1, 128, 1.0).unwrap();
        let mut values = vec![0.0f32; 3 * 1 * 128];
        values[0] = 1.0;
        apply_rotary(&mut values, 3, 1, 128, &one).unwrap();
        let expected = 1f32.cos();
        assert!((values[0] - expected).abs() < 1e-6);
    }
}
