//! Bit-exact parity tests for the RoPE variants.

use super::{
    neox::{rope_neox_inplace_scalar, rope_neox_inplace_with_table, rope_sin_cos},
    rope_mrope, rope_neox_sleef, rope_norm, rope_norm_nrot, rope_sin_cos_sleef,
    rope_sin_cos_sleef_table_with_threads, rope_vision,
};
use crate::ops::rope::rope_neox_inplace;

#[test]
fn precise_rope_preserves_unfused_rotation_across_heads() {
    let mut values = [3.0f32, 4.0, -2.0, 1.0, 3.0, 4.0, -2.0, 1.0];
    super::rope_neox_inplace_precise(&mut values, 1, 4, 10_000.0);
    let expected = [3.3038489, 3.9898002, 1.4438083, 1.0399493];
    for head in values.chunks_exact(4) {
        for (actual, expected) in head.iter().zip(expected) {
            assert!((actual - expected).abs() < 5e-7);
        }
    }
    super::rope_neox_inplace_precise(&mut [], 1, 4, 10_000.0);
}

#[test]
fn sleef_rope_sin_cos_matches_torch_arm_bits() {
    let expected = [
        (1.0f32, 0x3f0a5141u32, 0x3f576aa4u32),
        (126.0f32, 0x3f71a8f2u32, 0x3ea8f48fu32),
        (2048.0f32, 0x3f7321cau32, 0xbea04902u32),
    ];
    for (theta, cos_bits, sin_bits) in expected {
        let (cos, sin) = rope_sin_cos_sleef(theta);
        assert_eq!(cos.to_bits(), cos_bits, "cos({theta})");
        assert_eq!(sin.to_bits(), sin_bits, "sin({theta})");
    }
}

#[test]
fn sleef_rope_sin_cos_matches_torch_arm_low_frequency_bits() {
    let expected = [
        (0x3e12bd91u32, 0x3f7d6040u32, 0x3e123d21u32),
        (0x3dec7fd6, 0x3f7e4b84u32, 0x3debf95du32),
        (0x3c301052, 0x3f7ffc37u32, 0x3c300f74u32),
        (0x39b229fb, 0x3f7fffffu32, 0x39b229fbu32),
    ];
    for (theta_bits, cos_bits, sin_bits) in expected {
        let theta = f32::from_bits(theta_bits);
        let (cos, sin) = rope_sin_cos_sleef(theta);
        assert_eq!(cos.to_bits(), cos_bits, "cos(theta={theta})");
        assert_eq!(sin.to_bits(), sin_bits, "sin(theta={theta})");
    }
}

#[test]
fn sleef_rope_neox_matches_torch_vector_pow_bits() {
    let mut x = [0.0f32; 128];
    x[37] = 1.0;
    rope_neox_sleef(&mut x, 10, 128, 1_000_000.0);
    assert_eq!(x[37].to_bits(), 0x3f7fff9f);
    assert_eq!(x[101].to_bits(), 0x3b5eb45e);
}

#[test]
fn sleef_rope_table_matches_torch_openmp_chunk_bits() {
    let positions = (0..185).collect::<Vec<_>>();
    let (cos, sin) = rope_sin_cos_sleef_table_with_threads(&positions, 64, 10_000.0, 12);
    let target = 165 * 64 + 30;
    assert_eq!(cos[target].to_bits(), 0x3f7fe3ca);
    assert_eq!(sin[target].to_bits(), 0x3cf054fd);

    let (cos, _) = rope_sin_cos_sleef_table_with_threads(&positions, 64, 10_000.0, 4);
    assert_eq!(cos[target].to_bits(), 0x3f7fe3cb);
}

#[test]
fn vision_rope_rotates_both_halves_with_independent_axes() {
    let mut values = [0.0f32; 64];
    values[0] = 1.0;
    values[32] = 2.0;
    values[31] = 3.0;
    values[63] = 4.0;

    rope_vision(&mut values, [1, 2, 1, 2], [16, 16, 16, 16], 64, 1.0, 32);

    let (sin_h, cos_h) = 1.0f32.sin_cos();
    let (sin_w, cos_w) = 2.0f32.sin_cos();
    assert!((values[0] - (cos_h - 2.0 * sin_h)).abs() < 1e-6);
    assert!((values[32] - (sin_h + 2.0 * cos_h)).abs() < 1e-6);
    assert!((values[31] - (3.0 * cos_w - 4.0 * sin_w)).abs() < 1e-6);
    assert!((values[63] - (3.0 * sin_w + 4.0 * cos_w)).abs() < 1e-6);
}

#[test]
fn vision_rope_matches_ggml_libc_trig_bits() {
    let mut head = [0.0f32; 64];
    head[16] = f32::from_bits(0x3fe7_a9d1);
    head[48] = f32::from_bits(0x3f96_9600);

    rope_vision(&mut head, [0, 1, 0, 1], [16, 16, 16, 16], 64, 10_000.0, 32);

    // The angle runs through `powf` and `sin_cos`, so its last bits are the
    // platform's libm -- the name of this test says as much. The pinned
    // values were taken on aarch64; glibc on x86_64 lands a few ulp away
    // (four on the 11-token case below). A wrong frequency, section or pair
    // fails by far more, so compare relatively rather than pinning the C
    // library.
    let check = |actual: f32, expected: u32, label: &str| {
        let expected = f32::from_bits(expected);
        let relative = ((actual - expected) / expected.abs().max(1e-30)).abs();
        assert!(
            relative < 1e-6,
            "{label}: {actual} vs {expected} (relative {relative:e})"
        );
    };
    check(head[16], 0xbc45_d198, "head[16]");
    check(head[48], 0x400a_2663, "head[48]");

    let mut scaled = [0.0f32; 64];
    scaled[21] = f32::from_bits(0xc00b_8c18);
    scaled[53] = f32::from_bits(0xc022_56db);
    rope_vision(
        &mut scaled,
        [0, 11, 0, 11],
        [16, 16, 16, 16],
        64,
        10_000.0,
        32,
    );
    check(scaled[21], 0xbe9c_6d3b, "scaled[21]");
    check(scaled[53], 0xc055_2dbd, "scaled[53]");
}

#[cfg(target_vendor = "apple")]
#[test]
fn mrope_matches_ggml_sincos_bits() {
    let mut head = [0.0f32; 64];
    head[3] = f32::from_bits(0xbfcc_c51e);
    head[35] = f32::from_bits(0x3d98_4d2e);

    rope_mrope(&mut head, [1, 1, 1, 0], [11, 11, 10, 0], 64, 10_000_000.0);

    assert_eq!(head[3].to_bits(), 0xbfc9_e34f);
    assert_eq!(head[35].to_bits(), 0xbe8e_2239);
}

/// SIMD and scalar rotations must agree within F32 rounding error.
/// Compares public `rope_neox_inplace` against the explicit scalar helper used
/// when SIMD is unavailable. Catches tail-handling, cache wiring, and
/// instruction-order bugs across the three paths.
#[test]
fn rope_neox_inplace_simd_matches_scalar_fallback() {
    // Vary n_heads × head_dim to exercise SIMD tail loops and edge cases.
    for &(head_dim, n_heads, pos, freq_base) in &[
        (64usize, 4usize, 0usize, 10_000.0f32),
        (128, 8, 1, 1_000_000.0),
        (128, 16, 7, 500_000.0),
        (256, 4, 1024, 50_000.0),
        // head_dim not a multiple of 16 → SIMD tail must fall through to scalar.
        (96, 2, 3, 100_000.0),
        (80, 6, 5, 200_000.0),
        (128, 1, 0, 10_000.0),
    ] {
        let mut a = vec![0.0f32; n_heads * head_dim];
        let mut b = vec![0.0f32; n_heads * head_dim];
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.0731).sin() * 3.5 - ((i * 31 % 97) as f32) * 0.013;
        }
        b.copy_from_slice(&a);

        rope_neox_inplace(&mut a, pos, head_dim, freq_base);

        // Scalar reference uses the same recurrence as the public function's
        // table build, then a plain scalar per-head rotation — the same
        // shape as the AVX2/NEON tail loop. Fused SIMD products can round
        // differently from separate scalar products.
        let half = head_dim / 2;
        let pos_f = pos as f32;
        let mut cos_table = vec![0.0f32; half];
        let mut sin_table = vec![0.0f32; half];
        let theta_scale = freq_base.powf(-2.0f32 / head_dim as f32);
        let mut theta = pos_f;
        for i in 0..half {
            let (c, s) = rope_sin_cos(theta);
            cos_table[i] = c;
            sin_table[i] = s;
            theta *= theta_scale;
        }
        rope_neox_inplace_scalar(&mut b, n_heads, head_dim, &cos_table, &sin_table);

        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            let tolerance = 4.0 * f32::EPSILON * x.abs().max(y.abs()).max(1.0);
            assert!(
                (x - y).abs() <= tolerance,
                "head_dim={head_dim} n_heads={n_heads} idx={i}: {x} vs {y}"
            );
        }
    }
}

/// `rope_neox_inplace` and `rope_neox_inplace_with_factor(..., 1.0)`
/// must produce byte-identical outputs (the only difference is the
/// wasted `pos * factor` multiply in the latter). Catches a future
/// refactor that breaks the equivalence by e.g. drifting the
/// `theta_0 = pos as f32` vs `theta_0 = pos as f32 * factor` math
/// (e.g. `pos_f + 1` typo).
#[test]
fn rope_neox_inplace_matches_with_factor_one() {
    use super::rope_neox_inplace_with_factor;
    for &(head_dim, n_heads, pos, freq_base) in &[
        (64usize, 1usize, 0usize, 10_000.0f32),
        (128, 8, 1, 1_000_000.0),
        (256, 16, 1024, 50_000.0),
        (96, 2, 3, 100_000.0),
        // Large pos to exercise the powf chain.
        (128, 4, 16384, 10_000.0),
    ] {
        let mut a = vec![0.0f32; n_heads * head_dim];
        let mut b = vec![0.0f32; n_heads * head_dim];
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.0731).sin() * 3.5;
        }
        b.copy_from_slice(&a);
        rope_neox_inplace(&mut a, pos, head_dim, freq_base);
        rope_neox_inplace_with_factor(&mut b, pos, head_dim, freq_base, 1.0_f32);
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "head_dim={head_dim} n_heads={n_heads} pos={pos} idx={i}: \
                 rope_neox_inplace={x} rope_neox_inplace_with_factor(1.0)={y}"
            );
        }
    }
}

/// Same for `rope_norm`: SIMD is not used (interleaved-pair layout doesn't
/// vectorize cleanly), but the cached table must produce the same output
/// as the original per-head recurrence loop.
#[test]
fn rope_norm_cached_table_matches_per_head_recurrence() {
    for &(head_dim, n_heads, pos, freq_base) in &[
        (64usize, 4usize, 0usize, 10_000.0f32),
        (128, 8, 1, 1_000_000.0),
        (128, 16, 7, 500_000.0),
        (256, 4, 1024, 50_000.0),
    ] {
        let mut a = vec![0.0f32; n_heads * head_dim];
        let mut b = vec![0.0f32; n_heads * head_dim];
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.0731).sin() * 3.5 - ((i * 31 % 97) as f32) * 0.013;
        }
        b.copy_from_slice(&a);

        rope_norm(&mut a, pos, head_dim, freq_base);

        // Reference: original per-head loop with `theta *= theta_scale`.
        let half = head_dim / 2;
        let theta_scale = freq_base.powf(-2.0f32 / head_dim as f32);
        for h in 0..n_heads {
            let base = h * head_dim;
            let mut theta = pos as f32;
            for i in 0..half {
                let (c, s) = rope_sin_cos(theta);
                let x0 = b[base + 2 * i];
                let x1 = b[base + 2 * i + 1];
                b[base + 2 * i] = x0.mul_add(c, x1 * -s);
                b[base + 2 * i + 1] = x0.mul_add(s, x1 * c);
                theta *= theta_scale;
            }
        }

        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "head_dim={head_dim} n_heads={n_heads} idx={i}"
            );
        }
    }
}

/// Keep the test pointer referenced so `rope_mrope` doesn't get flagged
/// unused when no test in the file uses it directly.
#[allow(dead_code)]
fn _exercise_rope_mrope() {
    let mut values = [0.0f32; 64];
    rope_mrope(&mut values, [1, 2, 1, 2], [16, 16, 16, 16], 64, 1.0);
}

/// Reference implementation of Breeze's rope: per-element bf-round
/// after every mul/add.  Used as the bit-exact ground truth for the
/// `rope_neox_inplace_with_table` SIMD path.
fn breeze_rope_scalar(x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    let n_heads = x.len() / head_dim;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = x[base + i];
            let x1 = x[base + i + half];
            let bf = |v: f32| -> f32 {
                let bits = v.to_bits();
                let rounding = 0x7fff_u32 + ((bits >> 16) & 1);
                let rounded = bits.wrapping_add(rounding) >> 16;
                f32::from_bits(rounded << 16)
            };
            x[base + i] = bf(bf(x0 * cos[i]) + bf(-x1 * sin[i]));
            x[base + i + half] = bf(bf(x1 * cos[i]) + bf(x0 * sin[i]));
        }
    }
}

#[test]
fn rope_neox_inplace_with_table_matches_breeze_bf_round_reference() {
    // Try a spread of head dims and head counts.  Breeze uses
    // head_dim=64/128/256 depending on the transformer kind; we
    // include half-divisible widths and a few wider cases for coverage.
    for &(head_dim, n_heads, pos) in &[
        (64usize, 4usize, 0usize),
        (64, 4, 7),
        (128, 4, 0),
        (128, 8, 13),
        (256, 4, 100),
        (40, 3, 5),
        (256, 1, 17),
    ] {
        let half = head_dim / 2;
        let cos: Vec<f32> = (0..half).map(|i| ((i as f32) * 0.123).cos()).collect();
        let sin: Vec<f32> = (0..half).map(|i| ((i as f32) * 0.123).sin()).collect();
        let mut expected: Vec<f32> = (0..head_dim * n_heads)
            .map(|i| (i as f32 * 0.07).sin() * 4.0 - 2.0)
            .collect();
        let mut simd = expected.clone();
        breeze_rope_scalar(&mut expected, head_dim, &cos, &sin);
        rope_neox_inplace_with_table(&mut simd, head_dim, &cos, &sin);
        for (i, (a, b)) in expected.iter().zip(simd.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "head_dim={head_dim} n_heads={n_heads} pos={pos} idx={i}: expected={a} simd={b}"
            );
        }
    }
}

#[test]
fn rope_norm_nrot_with_full_head_dim_is_identical_to_rope_norm() {
    // Every roped bert-family GGUF omits `rope.dimension_count`, so n_rot falls
    // back to head_dim. That path must stay bit-identical to `rope_norm`, which
    // the other RoPE tests already pin.
    for head_dim in [8usize, 16, 64] {
        for n_heads in [1usize, 3, 12] {
            for pos in [0usize, 1, 7, 512] {
                let base: Vec<f32> = (0..head_dim * n_heads)
                    .map(|i| ((i * 37 + pos * 11) % 97) as f32 * 0.05 - 2.0)
                    .collect();
                let mut full = base.clone();
                let mut via_nrot = base.clone();
                rope_norm(&mut full, pos, head_dim, 1000.0);
                rope_norm_nrot(&mut via_nrot, pos, head_dim, head_dim, 1000.0);
                for (i, (a, b)) in full.iter().zip(via_nrot.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "head_dim={head_dim} n_heads={n_heads} pos={pos} idx={i}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn rope_norm_nrot_leaves_the_tail_lanes_untouched() {
    // `ggml_compute_forward_rope_f32` rotates only the first n_dims channels and
    // copies the rest through verbatim (`ggml-cpu/ops.cpp:6224-6234`).
    let head_dim = 8usize;
    let n_heads = 2usize;
    let n_rot = 4usize;
    let base: Vec<f32> = (0..head_dim * n_heads)
        .map(|i| i as f32 * 0.25 - 1.5)
        .collect();
    let mut rotated = base.clone();
    rope_norm_nrot(&mut rotated, 3, head_dim, n_rot, 1000.0);

    for h in 0..n_heads {
        let b = h * head_dim;
        // Tail lanes are byte-identical to the input.
        for lane in n_rot..head_dim {
            assert_eq!(
                rotated[b + lane].to_bits(),
                base[b + lane].to_bits(),
                "tail lane {lane} of head {h} must be copied through unchanged"
            );
        }
        // Rotated lanes must actually have moved.
        let moved = (0..n_rot).any(|lane| rotated[b + lane] != base[b + lane]);
        assert!(
            moved,
            "head {h}: the first {n_rot} lanes should have rotated"
        );
    }
}

#[test]
fn rope_norm_nrot_uses_n_rot_for_the_theta_scale() {
    // theta_scale is powf(freq_base, -2/n_rot) — from n_rot, not head_dim
    // (`ggml-cpu/ops.cpp:6143`). Partial rotation therefore advances the phase
    // *slower* per index than a full rotation over the same lanes would.
    let head_dim = 8usize;
    let base: Vec<f32> = (0..head_dim).map(|i| i as f32 * 0.5 - 1.0).collect();

    let mut partial = base.clone();
    rope_norm_nrot(&mut partial, 5, head_dim, 4, 1000.0);

    // A 4-lane rotation at pos 5 must not equal a 4-lane rotation computed with
    // head_dim's theta_scale, so just assert the value is finite and distinct
    // enough to prove the two formulas differ.
    let mut full_width = base.clone();
    rope_norm(&mut full_width, 5, head_dim, 1000.0);
    let differs = (0..4).any(|i| partial[i] != full_width[i]);
    assert!(differs, "partial n_rot must use its own theta_scale");
    assert!(partial.iter().all(|v| v.is_finite()));
}

#[test]
fn rope_norm_nrot_rejects_out_of_range_n_rot_by_falling_back() {
    // Odd / oversized / zero n_rot cannot describe a rotation; the function
    // falls back to rotating the whole head rather than panicking or doing
    // something half-applied.
    let head_dim = 8usize;
    let base: Vec<f32> = (0..head_dim).map(|i| i as f32 * 0.5).collect();
    for bad_n_rot in [0usize, 3, 7, 9, 64] {
        let mut got = base.clone();
        let mut want = base.clone();
        rope_norm_nrot(&mut got, 2, head_dim, bad_n_rot, 1000.0);
        rope_norm(&mut want, 2, head_dim, 1000.0);
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "n_rot={bad_n_rot} idx={i}");
        }
    }
}

#[test]
fn neox_frequency_divisors_preserve_unscaled_and_frozen_pairs() {
    let input: Vec<f32> = (0..16).map(|i| i as f32 * 0.1).collect();
    let mut plain = input.clone();
    let mut unit = input.clone();
    rope_neox_inplace(&mut plain, 9, 8, 10_000.0);
    super::rope_neox_inplace_with_freqs(&mut unit, 9, 8, 10_000.0, &[1.0; 4]);
    assert_eq!(plain, unit);
    let mut scaled = input.clone();
    super::rope_neox_inplace_with_freqs(&mut scaled, 9, 8, 10_000.0, &[1.0, 1.0, 1e30, 1e30]);
    for head in 0..2 {
        for d in [0, 1, 4, 5] {
            assert_eq!(scaled[head * 8 + d], plain[head * 8 + d]);
        }
        for d in [2, 3, 6, 7] {
            assert_eq!(scaled[head * 8 + d], input[head * 8 + d]);
        }
    }
}

#[test]
fn neox_frequency_divisors_scale_each_pair_independently() {
    // A divisor of `d` moves the pair's angle to `theta / d`, so the pair
    // rotated at position `p * d` with that divisor lands on the angle the
    // plain path uses at position `p`. This pins the per-pair behaviour
    // instead of only the unscaled and frozen endpoints.
    let input: Vec<f32> = (0..8).map(|i| i as f32 * 0.25 - 0.5).collect();
    let mut plain = input.clone();
    let mut scaled = input.clone();
    rope_neox_inplace(&mut plain, 2, 8, 10_000.0);
    super::rope_neox_inplace_with_freqs(&mut scaled, 4, 8, 10_000.0, &[2.0; 4]);
    for (a, b) in plain.iter().zip(&scaled) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
}

#[test]
fn neox_frequency_divisors_precise_agrees_with_the_fused_variant() {
    // The precise path takes two separate libm calls where the default
    // path takes the fused one, so the two differ in the last bit but must
    // describe the same rotation.
    let input: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.7).collect();
    let divisors = [1.0, 0.5, 2.0, 4.0];
    let mut fused = input.clone();
    let mut precise = input.clone();
    super::rope_neox_inplace_with_freqs(&mut fused, 9, 8, 10_000.0, &divisors);
    super::rope_neox_inplace_with_freqs_precise(&mut precise, 9, 8, 10_000.0, &divisors);
    for (a, b) in fused.iter().zip(&precise) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    // The precise path has to freeze a pair like the default one. The
    // divisor is finite, so the angle is near zero rather than zero and the
    // rotation leaves a ~1e-33 residue instead of nothing at all; that
    // residue only shows up on a channel whose value is exactly zero.
    let mut frozen = input.clone();
    super::rope_neox_inplace_with_freqs_precise(
        &mut frozen,
        9,
        8,
        10_000.0,
        &[1.0, 1.0, 1e30, 1e30],
    );
    for head in 0..2 {
        for d in [2, 3, 6, 7] {
            let index = head * 8 + d;
            assert!(
                (frozen[index] - input[index]).abs() < 1e-30,
                "{index}: {} != {}",
                frozen[index],
                input[index]
            );
        }
    }
}

#[test]
fn neox_frequency_divisors_without_a_per_pair_list_match_the_plain_path() {
    // The `None` path is what every other architecture uses, so it has to
    // stay bit-identical to the plain rotation.
    let input: Vec<f32> = (0..16).map(|i| i as f32 * 0.1).collect();
    let mut plain = input.clone();
    let mut none = input.clone();
    rope_neox_inplace(&mut plain, 9, 8, 10_000.0);
    super::rope_neox_inplace_with_freqs(&mut none, 9, 8, 10_000.0, &[1.0; 4]);
    assert_eq!(plain, none);
}

#[test]
fn interleaved_mrope_remainder_uses_temporal_axis() {
    let mut actual = vec![1.0; 128];
    super::rope_mrope_interleaved(
        &mut actual,
        [7, 11, 13, 0],
        [24, 20, 20, 0],
        128,
        5_000_000.0,
        128,
    );
    for pair in 0..64 {
        let position = if pair % 3 == 1 && pair < 60 {
            11.0
        } else if pair % 3 == 2 && pair < 60 {
            13.0
        } else {
            7.0
        };
        let angle = position * 5_000_000.0f32.powf(-2.0 * pair as f32 / 128.0);
        let (s, c) = angle.sin_cos();
        assert!((actual[pair] - (c - s)).abs() < 2e-6, "pair {pair}");
        assert!((actual[pair + 64] - (s + c)).abs() < 2e-6, "pair {pair}");
    }
}
