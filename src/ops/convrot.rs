//! The normalized 4-way Hadamard rotation used by Vidu's INT8 checkpoints.
//!
//! The rotation is a Kronecker power of the 4x4 matrix used by EntroPack.
//! Applying it axis by axis takes O(group log4 group) work instead of the
//! O(group^2) dense product.

/// Largest power-of-four divisor of `features` no larger than `requested`.
pub fn choose_group(features: usize, requested: usize) -> Option<usize> {
    if !is_group(requested) {
        return None;
    }
    let mut group = requested;
    while group >= 4 && !features.is_multiple_of(group) {
        group /= 4;
    }
    (group >= 4 && features.is_multiple_of(group)).then_some(group)
}

/// Whether `value` is a power of four of at least four.
pub fn is_group(value: usize) -> bool {
    value >= 4 && value.is_power_of_two() && value.ilog2().is_multiple_of(2)
}

/// Apply the rotation to every contiguous `group`-element group of every row.
pub fn transform_rows(
    values: &mut [f32],
    rows: usize,
    width: usize,
    group: usize,
) -> Result<(), String> {
    if rows == 0
        || width == 0
        || rows.checked_mul(width) != Some(values.len())
        || !is_group(group)
        || !width.is_multiple_of(group)
    {
        return Err("invalid convrot rows, width, or group".into());
    }
    for row in values.chunks_exact_mut(width) {
        for block in row.chunks_exact_mut(group) {
            transform_group(block);
        }
    }
    Ok(())
}

fn transform_group(values: &mut [f32]) {
    let mut stride = 1;
    while stride < values.len() {
        let span = stride * 4;
        for base in (0..values.len()).step_by(span) {
            for offset in 0..stride {
                let i0 = base + offset;
                let i1 = i0 + stride;
                let i2 = i1 + stride;
                let i3 = i2 + stride;
                let a = values[i0];
                let b = values[i1];
                let c = values[i2];
                let d = values[i3];
                values[i0] = (a + b + c - d) * 0.5;
                values[i1] = (a + b - c + d) * 0.5;
                values[i2] = (a - b + c + d) * 0.5;
                values[i3] = (-a + b + c + d) * 0.5;
            }
        }
        stride = span;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(group: usize) -> Vec<f32> {
        let seed = [
            1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0,
        ];
        let mut matrix = vec![1.0f32];
        let mut size = 1usize;
        while size < group {
            let mut next = vec![0.0f32; size * size * 16];
            for outer_row in 0..size {
                for outer_col in 0..size {
                    for inner_row in 0..4 {
                        for inner_col in 0..4 {
                            next[((outer_row * 4 + inner_row) * size * 4)
                                + outer_col * 4
                                + inner_col] = matrix[outer_row * size + outer_col]
                                * seed[inner_row * 4 + inner_col];
                        }
                    }
                }
            }
            matrix = next;
            size *= 4;
        }
        let scale = (group as f32).sqrt().recip();
        matrix.into_iter().map(|value| value * scale).collect()
    }

    fn direct(values: &[f32], group: usize) -> Vec<f32> {
        let matrix = dense(group);
        let mut output = vec![0.0f32; values.len()];
        for (index, value) in values.iter().enumerate() {
            for column in 0..group {
                output[column] += value * matrix[index * group + column];
            }
        }
        output
    }

    #[test]
    fn chooses_the_largest_divisor_up_to_256() {
        assert_eq!(choose_group(4096, 256), Some(256));
        assert_eq!(choose_group(10880, 256), Some(64));
        assert_eq!(choose_group(832, 256), Some(64));
        assert_eq!(choose_group(48, 256), Some(16));
        assert_eq!(choose_group(3, 256), None);
        assert_eq!(choose_group(16, 8), None);
    }

    #[test]
    fn fast_transform_matches_the_kronecker_matrix() {
        for group in [4, 16, 64, 256] {
            let values: Vec<f32> = (0..group * 2)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
                .collect();
            let mut fast = values.clone();
            transform_rows(&mut fast, 2, group, group).unwrap();
            for row in 0..2 {
                let source = &values[row * group..(row + 1) * group];
                let expected = direct(source, group);
                let actual = &fast[row * group..(row + 1) * group];
                for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 2e-5,
                        "group {group} row {row} index {index}: {a} != {b}"
                    );
                }
            }
        }
    }
}
